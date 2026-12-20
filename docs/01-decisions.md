# 01 — Decisions

Every row is a decision we are building on. "Because" is the shortest honest reason. Rejected alternatives are kept so we do not re-litigate them.

**Status 2026-12-07:** rows marked *Built:* record where the code went another way, with the measurement. Since 2026-12-06: the fast gate (`zn gate`, D15; the current experts fail it), a small VRAM expert cache (D18, D24), opt-in NVFP4 KV (D8), paged KV with prefix sharing in memory (D19, D23), and ZIR packages (D1, D22; docs/23). Rotation, allocation, QAT, the replay harness and recert are not built. See `10` sixth and seventh passes and `22`.

## Settled

| # | Decision | Because |
|---|---|---|
| D1 | **We own the weight format.** No llama.cpp / GGUF compatibility. | Every kernel, every layout, every bit allocation is ours to optimise. GGUF's block formats are a compromise across dozens of models. *Built:* own experts file (`Q4ZB`) beside the safetensors checkpoint; no `.qpk`. Since 2026-12-07 also a ZIR package (manifest + content-addressed shards, `zn zir build/verify`, docs/23) that `--model` loads. |
| D2 | **No cloud QAT.** All training happens on this machine. | Your requirement. Also makes the pipeline reproducible and free to re-run. |
| D3 | **Teacher = local BF16 [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED)**, streamed one block at a time. | Exact target base model (same `qwen4_moe` architecture: 40 layers, 30 GDN + 10 sparse attn, 256 experts top-8, 248,320 vocab; weight-only surgical edit including `lm_head.weight`, MTP/GDN intact). |
| D4 | **Per-expert mixed precision, allocated by measured KLD**, not by routing frequency. | Uniform 2.0 bpw MoE: GPTQ 11.37 PPL → hierarchical allocation 6.90 PPL. But a 2026 study found routing-frequency proxies can *worsen* KLD (p99 0.44 → 0.49). Measure, don't guess. *Built:* uniform per tensor class, not per expert; importance-weighted scales (`zn calib`). No allocation yet. |
| D5 | **8-level (3-bit) is the default expert width; 6-level (2.67-bit) for the cold tail.** | 6 levels only reaches 2.585 bpw on paper; byte-aligned it is 3 values/byte = 2.67 bpw with a 216-entry table needing two shuffles. 8 levels packs 8 values into 3 bytes and maps to 3 clean bitplanes. Uniform senary would be **13.4 GB — 2.7 GB smaller than the 16.1 GB mixed pack** — but the mixed pack spends those bytes on 4-bit `down_proj` and 3-bit hot experts, which the mixed-precision evidence says is worth far more than the level count. The KV compression pays for the difference. *Built:* 3-bit BP3 gate_up for every expert; no senary tier. 2-bit (KL 0.394) and 2/3 mixed (0.312) measured too lossy. |
| D6 | **Expert `down_proj` gets 4 bits; `gate`/`up` get 3.** | Both Unsloth's MLX recipe and the Strata packs independently spend extra precision on `down_proj`. It is the projection whose error lands directly in the residual stream. *Built:* yes. BP3 gate_up + Q4 down, 128-weight groups: KL 0.108, 12.97 GiB. |
| D7 | **Trunk, embeddings, lm_head at 6 bits. Router at BF16.** | The router decides *which* 1.1B parameters run. A wrong route is catastrophic, not a rounding error. It is 21M parameters — free to keep exact. *Built:* trunk on GPU as bf16, or int8 (f16 scale per 64) when bf16 does not fit (KL 0.114 vs 0.110). Routers stay bf16. |
| D8 | **KV cache at 4 bits** (rotated keys, per-channel; per-token values; fp16 sinks and recent window). | Your call, and the right one: 4-bit KV costs ≤0.03 nats in hybrid models, 2-bit risks the retrieval cliff. *Built:* **BF16 KV** (20 KiB a token) by default. NVFP4 KV is opt-in (`ZINC_KV=nvfp4`, 2026-12-07): 592 vs 2048 bytes a token and layer, mean KL ~1e-3 vs BF16 on the tiny model, not measured on the real model. No rotation, no fp16 window. |
| D9 | **GDN recurrent state stays BF16.** | Quantizing it to 4 bits costs ~1 nat and drops GSM8K from 0.600 to 0.345 in published measurements. It is 32 MiB. There is no reason to touch it. *Built:* f32, ~60 MB. |
| D10 | **Engram stays on NVMe** with a 3 GB hot-row cache in RAM. | 20B parameters at 4 bits is 10 GB — it would evict the experts. 16 row reads per token ≈ 30 µs from NVMe. Not a bottleneck. *Built:* PLE rows read in BF16 from the checkpoint mmap, `MADV_RANDOM` + row prefetch at step start (27 -> ~1 ms a token); no row cache. ZIR packages may store the rows as q8g128 or q4g32 (`--ple-codec`, docs/23); neither checked on the real model. |
| D11 | **Hybrid: decode runs routed experts on the CPU and everything resident on the GPU; prefill runs entirely on the GPU.** | Prefill is compute-bound and the GPU is ~10× the CPU. Decode is bandwidth-bound and DDR5 (70 GB/s) beats PCIe (25 GB/s) for the 443 MB of experts each token needs — the GPU's 608 GB/s is unreachable for data that must cross PCIe first. *Built:* prefill runs the trunk batched on the GPU but routed experts on the CPU; decode as planned (trunk resident, `devstep.zig`). |
| D12 | **`lm_head` must live in VRAM.** | It is 381 MB at 6 bits and must be read every single token. On CPU that is 5.4 ms — nearly as expensive as all 320 routed experts. On GPU it is 0.63 ms. *Built:* yes, bf16 or int8. |
| D13 | **One storage layout per tensor class:** packed bitplane for 2/3-bit experts, nibble for 4-bit `down_proj`, bundled for 6-bit trunk/embeddings/`lm_head`. | Storing both bitplane and bundled copies of 21.5B expert weights would add +8.05 GB to RAM and disk (`10` C25). Packed 3-bit bitplanes are 48 B per 128 weights — identical wire size over PCIe to bundled 3-bit — and unpack cleanly in-register on both AVX-512 (`vpdpbusd`) and CUDA (`(p0 >> lane) & 1`). *Built:* bitplane (BP3) for gate_up, nibble (Q4) for down, packed in the kernels' 8-row tiles. The GPU reads routed experts only from the VRAM expert cache, in these same tiles (a fill is a copy; D18). |
| D14 | **Calibration default: 1M tokens** (4 × 250K chunks), mixed code + prose, aligned to the deploy domain. `max` mode raises it to 4M if the time budget allows. | At 2 bits the calibration corpus matters far more than at 4 bits ("Beyond 4 Bits", 2026). Aligning calibration and training domain also speeds QAT convergence. *Amended 2026-12-04: this said 1.5M, which contradicted C9 in `10` — 1.5M tokens puts the run over the 30-minute promise.* *Built:* `zn calib` on any text; corpus size not fixed. |
| D15 | **Ship gate is measured, not assumed.** A pack that fails the gate is never installed. | "Not worse" has to be enforceable. See `04-quality-pipeline.md`. *Built (2026-12-07):* `zn gate` judges KL, top-1 and top-5 over several reference sets against `04`'s thresholds, exit 3 on a hard fail. Nothing refuses to install on it; the current experts (KL 0.108) fail it. |
| D16 | **No Domain LoRA.** Base pack only. | Explicitly out of scope per user direction; keeps the pack and runtime simpler and saves 1.5 GB of RAM/complexity. |
| D17 | **Translation-first. QAT is an escalation, not a default.** | Mixed-precision PTQ at 3.5 bpw is strong (Q-Strata: 6.90 PPL at 2.0 bpw, no training). QAT buys 20–30% of the remaining KL and is the largest engineering lift in the project. Run it only if the gate fails. |
| D18 | **A 2.2 GB VRAM expert cache, with hits on GPU and misses on CPU running concurrently.** | Reversed from an earlier rejection: I had assumed uniform routing. TurboQwenFare's real trace measures 45–50% hit rate from a 1 GiB cache holding only 6% of the pool. At 2.2 GB / 15.6% of the pool, 50–60% is defensible. *Built (2026-12-06):* `xcache.zig`, sized from free VRAM (`ZINC_XCACHE_MB`). On this desktop it holds 3–4 experts a layer and serves 14–22% of expert uses, no speedup above the noise (`21`). Routing measured as concentrated (`09` item 3). |
| D19 | **Prefix snapshot store: content-addressed 256-token KV pages + GDN state, exact token-prefix hash, refcounted blobs, crash-safe manifests.** | TurboQwenFare measured 1,963× restore (27 ms vs 53.5 s) with a byte-identical continuation. At 1M our snapshot is ~5.3 GB: 2.7 s to write, 2.7 s to restore, versus 4–6 min of prefill. Also enables branch forking for free. *Built:* prompt snapshots in memory and on disk (`~/.zinc/cache`), keyed by the first tokens. Since 2026-12-07 the KV rows sit in 256-token refcounted pages, copy-on-write, and a snapshot forks the page tables (`kv/pages.zig`). In memory only: no content hash, no on-disk pages. |
| D20 | **A routing-trace replay harness decides cache policy and cache quota, offline.** | Logs precision, recall, timeliness and wasted bytes separately. A prefetcher with 57% precision still added 56% traffic in their replay — only the harness catches that. The trace weights the calibration set but does **not** choose bit widths; KLD does (D4, `12`). *Built:* not built. |
| D21 | **CUDA is the only backend built now, behind a 16-verb HAL. HIP is a documented port path, not a second codebase. Vulkan/OpenCL/Metal rejected.** | The format, the quality pipeline and the CPU oracles are already device-neutral. A Vulkan abstraction costs 2–4× on the hot path to reach hardware we do not own. `13`. *Built:* CUDA via the Driver API + PTX; ROCm/Intel stubs load at runtime with no kernels. |
| D22 | **The pack is device-neutral; every per-machine number lives in a sidecar profile keyed by device id.** | Autotune tables, cache size, chunk size and thread plan are measurements, not artifacts. A pack that carries them is wrong on the second machine. `13`. *Built:* no profile; sizing is decided at load. The ZIR package (docs/23) carries no tuning numbers. |
| D23 | **Snapshots are append-only.** Sealed KV pages are immutable, so a later turn writes ~10 MB, not 5.3 GB. | Attention is causal: token *n*'s KV cannot change when *n+1* arrives. Seal on 128-token quantization-group boundaries or the content hash lies. `12`. *Built:* snapshots copy recurrent state and share KV pages (2026-12-07): full pages are immutable, the open tail page is copied on write. No sealing to disk. |
| D24 | **Fixed per-layer expert-cache quota (40 of 256 slots), LRU inside the layer — not a global LRU.** | A global LRU lets two hot layers starve the other 38 and makes hit rate unfalsifiable. The replay tunes the per-layer split; it ships in the profile, not the pack. `12`. *Built:* `xcache.zig` has a fixed quota per layer (from free VRAM, 3–4 slots here), LRU inside the layer, admission on the second miss. No replay tuning. |

## Rejected

| Option | Why not |
|---|---|
| Uniform senary (2.67 bpw) everywhere | 13.4 GB and leaves 4 GB of the budget unused. The 4 GB is worth more spent on `down_proj` and the sensitive experts than on shaving 0.33 bits everywhere. |
| Uniform 4-bit | 20 GB — does not fit with 1M context, and the phase-transition evidence says 3 bits with QAT is within noise of 4 bits. |
| 2-bit KV cache as default | NeurIPS 2026: affine KV quantization moves the retrieval cliff from 96K to 32K, and int8 vs int4 make *no difference* — it is structural, not precision. 4-bit + rotation is the safe default; 2-bit is an experiment behind a flag. |
| SSD expert streaming | At 16 GB the experts are RAM-resident. Streaming 443 MB/token from NVMe at 5 GB/s would be 89 ms/token. |
| Cross-layer expert prefetch | Predicts only 7% of the next layer's experts and costs **+56% total traffic** in TurboQwenFare's measured replay. See `12` R1. |
| Trace-shaped on-disk layout | Gained 3.61% on the recorded trace and **lost 16.1% near 4K context**. See `12` R2. |
| Fine-grained per-expert pipelining | Slower than coarse overlap *and* changed the generated output. See `12` R3. |
| Cloud QAT / rented H100 | Your requirement, and it would break the "re-run it whenever you want" property. |
| Low-rank compression of keys instead of quantization | The KV-offload study found low-rank key projection degrades retrieval badly; quantization preserves it better at the same ratio. |
| Quantizing the GDN state | Costs ~1 nat. It is 32 MiB. Absurd trade. |
| Routing frequency as the precision signal | Published counterexample: allocation driven by routing phase *increased* p99 KLD. Use measured output error. |
| 31-bit-aligned 12-symbol senary packing (2.583 bpw) | Needs bit-unaligned reads across word boundaries. Kills the kernel to save 0.09 bits. |

## Numbers that drove the decisions

| Measurement | Value | Source |
|---|---|---|
| Dense int8 GEMV, one Zen 5 core | ~555 G-MAC/s | lut_mm (9950X, AVX-512 VNNI) |
| Ternary LUT GEMV, one Zen 5 core | ~704 G-MAC/s at 1.6 bpw | lut_mm (5 trits/byte, `vpermt2w`) |
| DDR5 effective bandwidth | ~70 GB/s | estimate; measured 44–49 GB/s at 4800 MT/s (`10` C32); now DDR5-6000, not re-measured |
| PCIe 4.0 x16 effective | ~25 GB/s | spec minus overhead |
| RTX 3070 Ti VRAM bandwidth | 608 GB/s | spec |
| RTX 3070 Ti FP16 tensor, realistic | ~25 TFLOPS | 87 peak, 30% efficiency assumed |
| Uniform 2.0 bpw MoE PPL | 11.37 (GPTQ) → 6.90 (allocated) | Q-Strata, 2026 |
| 2-bit QAT KL reduction from loss-aware reconstruction | −29% | QUASAR, 2026 |
| 2-bit distillation retention gain | MATH-500 35.3% → 69.7% | OPD, 2026 |
| 13B fine-tune at 2–4 bits on 8 GB | feasible, forward-only | ZeroQAT, 2026 |
| 4-bit KV cost in GDN hybrid | ≤0.03 nats | Joint KV/state study, 2026 |
| 4-bit GDN state cost | ~1 nat, GSM8K 0.600→0.345 | same |
