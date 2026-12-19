# 11 — Transfers and scheduling

Question this doc answers: **why not batch the CPU↔GPU traffic, or use zero-copy?**

**Status 2026-12-07:** copies and stream waits, no mapped ring with spinning flags (§4). The handoff buffers are page-locked, so the copies go direct. CUDA graphs are built: one graph per run of launches between copies (`ZINC_NO_GRAPHS=1` turns them off). The trunk stays in VRAM within a token (`devstep.zig`); each layer sends x and the router logits down in one copy and the routed sum up: ~78 round trips a token (was ~330). The router runs on the GPU in bf16, not on the CPU (§4). In decode each selected expert's rows split in 2 pool tasks (`ZINC_EXPERT_PARTS`, 2 beat 1 and 4 in `zn bench experts`). In prefill the experts run batched over the chunk's tokens (§6 for prefill only). Pool workers are pinned to physical cores by default (`ZINC_PIN=0` turns it off). Lookup-draft speculation measured a loss (`21`); MTP drafting is built, opt-in, unmeasured (`09` item 4).

Short answer: the transfers are 4–8 KB and the cost is *latency*, not bandwidth, so batching them saves almost nothing. Zero-copy is worth doing for the activations and catastrophic for the weights. And the batching that *would* help — several tokens per weight read — is mostly defeated by the fact that this model is sparse: different tokens use different experts, so a batch does not amortise the dominant cost.

## 1. Why the layers cannot be batched

Per token the dependency chain is strictly linear:

```
attention₀ → router₀ → experts₀ → attention₁ → router₁ → experts₁ → … → lm_head
```

Layer 1's attention needs layer 0's expert output. There is no parallelism to expose inside one token. Batching the 40 handoffs into one is not an optimisation, it is a different (impossible) schedule.

## 2. Why batching tokens barely helps — the MoE trap

For a **dense** model, putting two tokens through the same GEMM halves the weight traffic per token: read the weights once, multiply twice. That is the classic reason batching wins.

This model is not dense. Two tokens touch two different sets of 8 experts out of 256. If the overlap between their choices is `o` (fraction of shared experts), the weights that must be read for the pair are `16 − 8o` experts instead of 8, so bytes **per token** are:

| Routing overlap `o` | Experts read per pair | MB per token | Saving |
|---|---|---|---|
| 0 (independent) | 16 | 11.0 | **0%** |
| 0.25 | 14 | 9.7 | 12% |
| 0.50 | 12 | 8.3 | 25% |
| 1.00 (identical) | 8 | 5.5 | 50% |

Published acceptance for this model's MTP head is 0.89 at depth 1, and the measured end-to-end gain is ~1.3×. Both are consistent with roughly 40–50% routing overlap between adjacent tokens — real, but nowhere near the 2× a dense model would get.

**So: speculation on this architecture is a compute and latency win, not a weight-traffic win.** Budget it at 1.3×, not 1.9×. Anything more requires a routing-aware batch (grouping requests whose router outputs agree), which is a serving-engine trick and pointless at batch 1.

TurboQwenFare measured the real overlap on this model family: over 5,080 real consecutive (layer, step) pairs, an accepted boundary+draft pair needs **20.81% fewer expert bytes** than fetching each token's experts independently (`12`). That corresponds to `o ≈ 0.42`, between the 0.25 and 0.50 rows. Use 20.81%, not the 50% guess.

Batching *independent* requests (several tool calls at once) would amortise weight reads the same way — and hit the same overlap wall, while adding queueing latency. Single user, latency first: rejected.

## 3. The transfer itself is latency-bound, not bandwidth-bound

Per layer we move one hidden state: 2048 values. At bf16 that is **4 KB**; at fp32, 8 KB.

| Mechanism | Per-layer cost | 40 layers | Notes |
|---|---|---|---|
| `cudaMemcpy` D2H + H2D + stream sync | ~12 µs | 0.48 ms | what the design currently budgets |
| Pinned + zero-copy, CPU polls a flag | ~3 µs | 0.12 ms | GPU writes straight into host memory |
| Same, with router moved to CPU | ~2.5 µs | 0.10 ms | removes one dependency |

At 4 KB, PCIe bandwidth is irrelevant (0.16 µs of transfer). Everything else is API call overhead, kernel launch, and the round-trip latency of the dependency. That is why "batching" cannot help: there is nothing to batch *into*. The only wins are removing the API call and removing the sync.

## 4. The zero-copy design

Two host buffers per layer boundary, allocated with `cudaHostAlloc(..., cudaHostAllocMapped)`, mapped into the GPU address space once at startup. Neither side ever calls `cudaMemcpy`.

```
host ring:  [hidden_a] [hidden_b] [flag_a] [flag_b]
GPU:        writes attention output into hidden_n, sets flag_n (system-scope atomic)
CPU:        spins on flag_n, runs router + experts, writes hidden_n+1, sets flag_n+1
GPU:        next layer's kernel already spin-waits with __nanosleep backoff
```

Three consequences:

1. **No `cudaMemcpy`, no `cudaStreamSynchronize`** in the token loop. Saves ~0.35 ms/token.
2. **The router moves to the CPU.** It is 0.5M parameters per layer (1 MB) and ~2 µs of work. Doing it on the CPU means the CPU can dispatch expert fetches the instant the hidden state lands, instead of waiting for a GPU round trip to read logits back. The GPU keeps only attention/GDN and the shared expert.
3. **Correctness risk.** The router must produce bit-identical top-8 choices to the reference. This is oracle-testable and must be tested: a single flipped expert choice changes the output far more than any quantization error.

*§4 not built.*

### The hard rule

**Zero-copy applies to activations only, never to weights.** Reading the ~443 MB of expert weights a token touches over PCIe (25 GB/s) gives the 17.7 ms/token disaster computed in `02`. The mapped region is a few kilobytes of ring buffer; the pack stays in host DRAM and is read by CPU cores at 70 GB/s.

## 5. Kernel launch: graphs, not a spinning megakernel

40 layers × (attention, GDN, shared expert) is 80–120 launches per token. At ~5 µs each that is 0.4–0.6 ms — comparable to the handoff cost.

- **CUDA graphs**: capture the per-layer kernel sequence once, replay per token, update only the expert-index parameters (`cudaGraphExecKernelNodeSetParams`). Launch overhead drops to ~1 µs total.
- **Persistent megakernel** (one kernel spinning on host flags for the whole token): faster still, but it monopolises the GPU. With two 240 Hz displays the compositor will miss frames. Rejected.

Use graphs. They are safe with a live desktop. *(Built: graphs between copies; a step that fails drops its open segment.)*

## 6. The batching that *is* worth doing: experts within a layer

Per layer a token needs 8 experts, each 1.38 MB at 3.5 bits. Run as 8 independent GEMVs, that is 8 concurrent streams from 8 scattered addresses — DDR5's prefetchers do not like it, and the activation vector is re-read 8 times.

Run as one **batched GEMV** over the layer's expert union:

- one contiguous read of 11 MB instead of 8 interleaved 1.38 MB reads;
- the activation (4 KB) read once, kept in L1;
- one loop, one accumulator, no per-expert setup.

Expected: 5–8% on the expert path (6.3 → 5.8–6.0 ms). This is the only "batching" in the design that touches the dominant cost, and it is a kernel-layout change, not a transfer change.

## 7. The hidden cost nobody budgets: thread barriers

Eight CPU threads × 40 layers = **320 fork-join points per token**. A naive `pthread_barrier` costs 2–5 µs under contention → 0.6–1.6 ms, which would be 10% of the token and larger than everything in §3.

Design:

- Fixed expert assignment per thread (round-robin by expert id), no work stealing.
- Each thread accumulates into its **own** 512-float buffer; thread 0 merges the 8 buffers in fixed order after the barrier (deterministic, < 2 µs in L1; see `10`).
- One sense-reversing spin barrier per layer, not two.
- Threads pinned to physical cores; SMT siblings left for the indexer and the OS.

Budget: 320 × ~0.3 µs = **0.1 ms**.

## 8. Revised accounting

*Estimate. Measured decode: best 30.9 tok/s, experts DRAM-bound.*

| Item | Phase 1 | With §4–§7 |
|---|---|---|
| Expert matmul | 6.30 ms | 5.85 ms |
| CPU↔GPU handoff | 0.50 | 0.10 |
| Thread barriers | 0.30 (unbudgeted) | 0.10 |
| GPU resident work | 2.36 | 2.36 |
| MTP amortised | 1.26 | 1.26 |
| **Serial total** | **10.72** | **9.67** |
| **Realistic (×0.55)** | **~51 tok/s** | **~57 tok/s** |

Roughly **+12%**, from three changes that are each a day of work. Worth doing after the first pack runs, not before.

## 9. How to verify rather than believe

1. `nsys profile` one decode step: count memcpys, syncs and kernel launches. If it shows more than 3 memcpys per token, the ring is not working.
2. Measure the handoff directly: timestamp before writing the flag and after the CPU sees it, 10,000 iterations, report p50/p99. p99 matters more than p50 — one 200 µs outlier per token is 2% of throughput.
3. Run the router on CPU vs GPU over 100K tokens and diff the top-8 sets. Any mismatch is a bug, not a rounding difference.
4. Compare batched vs unbatched expert GEMV on the same weights, same thread count, 1M tokens.

## 10. Rejected, with reasons

| Idea | Why not |
|---|---|
| Batch the 40 layer handoffs into one | Layers are strictly sequential; impossible. |
| Zero-copy the weight pack | 16.1 GB over PCIe = 17.7 ms/token. The single worst idea in this document's neighbourhood. |
| Persistent spinning megakernel | Starves the compositor on 240 Hz displays; frame drops are a worse user experience than 0.3 ms. |
| Continuous batching of independent requests | Amortises weights only by routing overlap, adds queue latency. Wrong trade for one user. |
| GPUDirect Storage for the engram | Engram reads are 16 KB/token; NVMe latency is already 30 µs and hidden. No win. |
| Work-stealing thread pool | Sync cost exceeds the imbalance it fixes when experts are uniform in shape. |
