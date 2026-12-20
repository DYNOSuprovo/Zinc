# 12 — What TurboQwenFare already proved

Source: `/home/brook/data/TurboQwenFare` (read 2026-12-04). A Rust engine for Qwen3.6-35B-A3B under a hard 4 GiB wall, with a Qwen4 port plan already written. It is the closest prior art to this project, and it has **measured** things we were estimating — including two things it measured as losses that we had assumed were wins.

Every number below is quoted from its own qualification records, not from a paper.

**Status 2026-12-07:** prefix snapshots in memory and on disk (`snapshot.zig`, `disk_cache.zig`, `~/.zinc/cache`), keyed by the prompt's first tokens — not content-addressed. In memory the KV rows are in 256-token refcounted pages, copy-on-write, and a snapshot forks the page tables (`kv/pages.zig`), so branches share their prefix (§1's branch forking, in memory only). Chunked layer-outer prefill (512 tokens), experts batched over the chunk. A VRAM expert cache (`xcache.zig`): per-layer quota, LRU inside the layer, admission on the second miss; 3–4 slots a layer here (`21`). The experts are copied into anonymous memory with `MADV_HUGEPAGE` when they cannot be locked (§ huge pages; no `MADV_COLLAPSE`). MTP drafting with the base model's head, opt-in, no adaptive controller. Not built: replay harness, PLE row cache, content-addressed pages on disk, reserve-before-allocate. `src/kv/store.zig`, `sched/expert_cache.zig` and `trace/trace.zig` are tested sketches, not wired in.

## The measured record

| Finding | Number | Where | What it means for us |
|---|---|---|---|
| Prefix snapshot restore | **1,963×** (27 ms vs 53.5 s), byte-identical continuation | `phase-30-prefix-store.md` | The single biggest win available. Copy the design. |
| TQKV-Q4 KV at 1M | **5.349 GiB** | `phase-49-1m-research.md` | Our 5.37 GB estimate was close: 5.349 GiB is 5.74 GB. |
| Selective attention at 1M | **649×** faster, 0.15% of tokens selected, important page still recalled | `phase-32-tqattn.md` | Validates the indexer-first design at the exact scale. |
| Full attention at 1M | **80.5 s per step** (compute alone) | `phase-49` | Without selection, 1M is impossible. Non-negotiable. |
| MTP expert-union savings | **20.81%** fewer expert bytes over 5,080 real consecutive pairs | `phase-33-mtp.md` | Replaces my 40–50% overlap guess. |
| Chunked prefill + expert dedup | **2.18× fewer fetches**, 1.81× TTFT | `phase-26-prefill.md` | Confirms layer-outer chunking. |
| Decode time in expert I/O | **78%** of 2.34 s/token on a 139 MB/s drive | `phase-25` | The I/O wall is real when weights are on disk. |
| LRU vs LFU eviction | LRU **~36% fewer bytes** | `phase-21` | Use LRU, not LFU. |
| QSA geometry | 4-token key groups, ≤512 groups selected, ≤2,048 tokens | `qwen4-port-plan.md` | Matches our indexer model exactly. |
| Active parameters | **~3.8B**, not 3B; **four residual streams** | `qwen4-port-plan.md` | Prefill FLOPs go up ~27%. Corrected in `07`. |
| PLE size | **20.5B**, in decoder layer 2, **16 rows per token** | `qwen4-port-plan.md` | Our "engram". Row-granular, not expert-granular. |

## What we take

### 1. The prefix snapshot store (biggest single win)

Their design, which we should copy almost exactly:

- **256-token sealed KV pages**, each with a BLAKE3 content hash computed at seal time.
- **Content-addressed storage**: the page hash *is* the filename. No second hash, no manifest of offsets.
- **Exact token-prefix hash** (BLAKE3 over the input token IDs) as the lookup key. Exact match only in v1.
- **Reference-counted blobs**: two snapshots sharing a system prompt share the same on-disk bytes; evicting one never corrupts the other.
- **GDN state serialized alongside** the KV pages, same content-addressing.
- **Crash-safe**: temp file, fsync, atomic rename, parent-dir fsync.

Result on their machine: restoring an 8-token prefix took 27 ms versus 53.5 s from scratch, and the continuation was byte-identical.

For us at 1M the numbers scale but the mechanism does not change. A snapshot is ~5.3 GB of already-quantized pages: **write 2.7 s, restore 2.7 s at 2 GB/s**, versus 4–6 minutes of prefill. That is a 100×+ win on every follow-up turn, and it is the difference between "agentic coding is usable" and "every turn re-reads your repo".

It also gives us something they have not built: **branch forking**. Because pages are content-addressed and refcounted, three speculative agent branches share every page up to the fork point. Three branches cost one prefix plus three deltas, not three full contexts.

### 2. The routing-trace replay harness

This is the answer to "a 500 MB cache for tracking hits and misses", and it is better than a cache.

Their pipeline: capture exact router decisions (`.json` route trace), then replay them through a **byte-budgeted simulated cache** with a prefetch queue, logging four things separately — **precision, recall, timeliness (late arrivals), and wasted bytes**. Policies are compared offline in seconds instead of A/B-ing the live engine.

The discipline is the valuable part: a prefetcher can have 57% precision, 28% recall, cut demand misses 29%, and still be net-negative on total traffic. Only the replay shows that.

Our version:

- Trace format: 328 bytes per token (token id + flags + 40 layers × 8 expert ids as `u8` — 256 experts fit a byte exactly). 500 MB holds **1.6M tokens** of routing. Specified in `14`.
- Replay a 2.2 GB VRAM cache at 3.5 bits (~1,600 experts) and report hit rate per layer, plus bytes saved per hit.
- The same trace weights the **calibration set** and tunes per-layer **cache quotas** (while measured KLD chooses bit widths per D4; see resolution below).
- Run it at translation time and ship the resulting cache prior in `<pack>.qprof` (never in the pack header, per D22), so the cache boots warm.

### 3. The VRAM expert cache — revived, with the right arithmetic

I killed this in `10-corrections.md` because I assumed uniform routing: 2 GB holds 36 of 256 experts per layer, 14% of calls, not worth 1.2 ms of split dispatch.

**Their trace says routing is far more skewed than that.** A **1 GiB** cache at 4.5 bits (620 experts, 6% of the pool) measured a **45–50% hit rate** on a real 128-token greedy trace. That is topic locality: within a session, the same experts keep being chosen.

Redo the arithmetic with their number and a 2.2 GB cache at 3.5 bits (~1,600 experts, 15.6% of the pool): a hit rate in the **50–60%** range is the defensible estimate, not 14%.

Why their Phase 20 measured GPU-resident experts at 0.96× (no win): on Metal the GPU shares memory with the CPU, so moving an expert to the "GPU" moves it nowhere. On a discrete card the hit is served at 608 GB/s instead of 70 GB/s. **Their negative does not transfer; the mechanism is different.**

The design: hits are batched into one grouped GEMM on the GPU, misses run on the CPU, and the two run **concurrently** because both depend only on the router output. The critical path becomes the larger of the two, not their sum.

### 4. PLE rows get their own cache class

20.5B parameters in one layer, 16 rows read per token. Their port plan is explicit that the expert cache is the wrong shape for this: it needs **row-granular residency**, not whole-expert admission.

This is where the user's "500 MB cache" instinct actually lands. At 4 bits a row is ~1 KB, so 500 MB holds ~500K of 10M rows. Code corpora repeat identifiers, library names and keywords heavily, so an LRU row cache should hit well — and a miss costs one 4 KB NVMe read (~100 µs), which is 1% of a token.

### 5. Chunked, layer-outer prefill with expert dedup

Their measured 2.18× reduction in expert fetches comes from processing a chunk layer by layer and computing the **union** of the chunk's routes, so each expert is read once and reused by every row that needs it.

For us the same structure does something even better: at a 16K chunk, ~570 tokens land on each expert, so the weight read is amortised 570× instead of 1×. That is why prefill is compute-bound and decode is not.

### 6. Adaptive MTP with hysteresis

Copy their controller wholesale: a rolling window of net benefit (`emitted − 1`), separate enable/disable thresholds, and a decision only after a full window. No flapping, and MTP turns itself off when the draft stops paying.

### 7. Reserve-before-allocate

Their memory broker forbids "allocate, then report" and refuses a context it cannot fit, printing the reservation it would have needed. That is exactly what our 17-GB-RAM problem needs: refuse at startup with a number, never swap.

## What we reject — their negatives save us weeks

### R1. Cross-layer expert prediction

Copying layer *n*'s route predicts **7%** of layer *n+1*'s. Their measured prefecth: 42–57% precision, but **+56% total SSD traffic** at production capacity because wasted speculation competes with demand reads. Prefetch stays off by default.

This kills the "one layer of lookahead" I put in `07`. Removed.

### R2. Trace-shaped on-disk layout

Co-routing-aware file layout gained **3.61%** on the recorded workload and **lost 16.1% near 4K context**. Ordering the pack by routing statistics is a treadmill. We order by *expert id* and by nothing else.

### R3. Fine-grained expert pipelining

Launching each expert as its own read completes was **slower** (4.799 → 4.648 tok/s) *and changed the output*. Coarse overlap wins. Do not interleave at expert granularity.

### R4. Router lookahead as a default

Running layer *n+1*'s router early is the only predictor with a real hit rate, but it helped one machine and slowed another. Tunable, never default.

## What still has to be measured on *this* machine

Their target is unified-memory Apple silicon with an SSD backing store. Ours is discrete GPU + 32 GB RAM + everything resident. Three of their numbers do not transfer directly:

1. **Expert cache hit rate on Qwen4.** Their 45–50% is Qwen3.6 on a 128-token trace with a 1 GiB cache. Ours is a different model and a 2.2 GB cache. Measure with the replay harness before quoting a throughput number.
2. **GPU-resident expert speedup.** Their 0.96× is unified memory. Ours must be measured with the split dispatch in place.
3. **Prefill FLOPs.** Their port plan says ~3.8B active parameters and four residual streams, which is ~73% more work than our 2.2B estimate. Prefill may be 4–6 min (C11, unmeasured), not 3–4.

## New ideas in the same family — with numbers

The first six came out of the TQF pass. Checking them against our own arithmetic changed three of them and turned up five more. Every row now has a number and a decision.

| Idea | Number | Decision |
|---|---|---|
| **Session warm-start** | 2.2 GB over PCIe = 88 ms | **Do it during prefill, not at boot.** 88 ms disappears inside 4–6 minutes of prefill, so it is free and should be on by default. Seed from the previous trace; fall back to LRU if the project changed. |
| **Tool-result cache** | saves tokens, not milliseconds | **Harness layer, not engine.** Key on `(tool, args, mtime, size, content hash)`, read-only tools only. The engine just sees a shorter prompt and a prefix hit. |
| **Forked branches share pages** | 3 branches = 1 prefix + 3 deltas | **Yes**, but garbage-collect by mark-sweep from the manifests rather than trusting refcounts alone. A refcount bug deletes a live page; a sweep cannot. |
| **Bit allocation from the trace** | — | **Contradicts D4 as written.** Resolved below. |
| **Huge pages for the pack** | 108K → ~210 TLB entries/token, ~0.5 ms | **Yes, but not the way I wrote it.** `MADV_HUGEPAGE` does nothing on a file mapping. See below. |
| **PLE row working set** | 16 rows/token, ~1 KB/row at 4 bits | **Yes, but 500 MB is the wrong size for it.** 500 MB is the *trace* store; the PLE cache wants 1–3 GB, and the RAM budget already carries 3 GB. |

### The bit-allocation contradiction (resolved — this supersedes the bullet in §2 above)

D4 says bits are allocated by measured KLD, because a 2026 study found routing-frequency proxies made p99 KLD *worse* (0.44 → 0.49). A routing trace is a routing-frequency proxy. So "bit allocation from the trace", as this document first wrote it, contradicted a decision we already made on better evidence.

The fix is to separate two jobs the trace can do:

1. **Weight the evaluation, not the decision.** The trace says which tokens and which experts your corpus actually exercises. Use it to build a domain-weighted calibration set, then let measured KLD choose the widths. The trace changes *what you measure on*; it does not choose the bits. D4 survives intact and the data still gets used.
2. **Tune cache quota, which carries no quality risk.** How many slots each layer gets is a pure runtime decision: getting it wrong costs hit rate, never accuracy. The trace is exactly the right signal there, and it can be re-tuned per project.

So: **trace → calibration weighting and cache quotas. KLD → bit widths.** Two knobs, two signals, no conflict.

### Huge pages: the obvious fix does not work

The TLB arithmetic stands. 443 MB of expert weights per token at 4 KB pages is 108K distinct pages, each touched once, so each costs a TLB miss. At ~25 cycles amortised that is ~2.7M cycles ≈ **0.5 ms, 6% of a 7.3 ms token**.

But `madvise(MADV_HUGEPAGE)` on the pack's `mmap` does nothing, because transparent huge pages back *anonymous* memory, not file-backed page cache. Three things that do work:

| Approach | Cost | Risk |
|---|---|---|
| `MAP_HUGETLB`, 2 MB or 1 GB pages, reserved at boot | must set `vm.nr_hugepages`; 1 GB pages means reserving 17 GB at boot | reservation can fail after boot; brittle |
| **Load the pack into anonymous memory, then `MADV_HUGEPAGE` + `MADV_COLLAPSE`** | 16.1 GB from NVMe at ~5 GB/s = **3.2 s at startup** | none; also removes page-cache eviction under memory pressure |
| tmpfs/memfd with `shmem_enabled=force` | same RAM, an extra copy | another moving part |

**Recommended: anonymous plus `MADV_COLLAPSE`.** It costs 3.2 s once and fixes two problems at the same time: the pack can no longer be evicted (with 3.7 GB spare, page cache is not safe), and the hardware prefetcher gets 2 MB runs instead of stopping at every 4 KB boundary. That second effect may be worth more than the TLB itself, and neither is measured yet.

Caveat: 16.1 GB anon + 5.7 GB KV + 3 GB engram = 24.8 GB. That is L0 exactly, and it does not fit L1.

### Snapshots are append-only, and that changes the cost by 500×

D19 describes a snapshot as 5.3 GB written and restored. True for the first snapshot of a session, wrong for every one after it.

KV pages are immutable. Token *n*'s keys and values do not change when token *n+1* arrives, because attention is causal. A sealed 256-token page is a constant byte string. So a turn that adds 2K tokens writes **8 new pages ≈ 11 MB**, not 5.3 GB — ~6 ms at 2 GB/s. The GDN recurrent state is the exception: 32 MiB rewritten in full, 16 ms.

Two conditions:

- **A page is sealed only when it is full.** 256 tokens is exactly two 128-token quantization groups, so a full page can never straddle a group and appending cannot change a sealed page's bytes. The ragged tail is never sealed — it stays in the fp16 recent window and is recomputed, costing at most 255 tokens of re-prefill (~70 ms at 1M). This is the resolution of the seal-boundary concern, and it is why the page size stays 256 rather than shrinking to 128.
- The fp16 recent-window tail is recomputed each turn and is not part of the immutable set. It is 80 MB; just rewrite it.

With that, snapshotting every turn boundary is cheap enough to be unconditional, and a crash costs one turn instead of the session.

### Per-layer cache quota, not a global LRU

2.2 GB / 40 layers = ~55 MB per layer = **40 of 256 slots per layer** at 1.376 MB per expert. That is the natural reading of "1,600 experts", but it should be an explicit rule rather than a global LRU across all 10,240.

A global LRU lets two hot layers eat the entire cache and starve the other 38. Hit rate then depends on which layer happened to run hot, which makes the throughput claim unfalsifiable. A fixed per-layer quota with LRU inside the layer guarantees every layer has 40 candidates at all times.

The replay harness then tunes the quota per layer — early MoE layers tend to be general, late layers specialised, so a 30/50 split may beat 40/40 — and the tuned quota ships in the per-machine profile (`13`), not the pack.

## What the CPU cache can and cannot do

You asked specifically about using the CPU cache. The answer is clarifying, and mostly negative:

- **It cannot hold experts.** 32 MiB of L3 spread over 40 layers is 0.8 MiB per layer; one expert is 1.376 MB. You cannot hold even one expert per layer.
- **It cannot beat the VRAM cache.** The hot set is 40 experts × 40 layers × 1.376 MB = 2.2 GB. L3 holds **1.5%** of it.
- **There is no reuse inside a token.** Every weight byte is touched exactly once per token, so L1/L2 hit rate is not the lever. The only genuinely reused data is the 4 KB activation vector, the 216-entry LUT, the per-group scales, and `sum_a` — all tiny, all already resident by design (`08`).
- **Prefill is the opposite, and that is the whole point.** Inside a 16K chunk each expert is reused ~570 times, and one layer's 8-expert union is 11 MB — it fits in 32 MB of L3 with room to spare. That is *why* chunked prefill is compute-bound. On the GPU it is irrelevant; on a CPU-only build it is the single most important optimisation.
- **The one real memory-system win is the TLB**, worth ~6%, and it needs huge pages, not cache blocking.

So "use the CPU cache better" has no headroom in decode. The hierarchy is already doing everything it can; the problem is that 443 MB per token has to cross a 70 GB/s bus at all.

## Two more, and two rejections

| Idea | Number | Note |
|---|---|---|
| **Context ordering discipline** | free | Stable prefix first (system prompt, repo map, tool schemas), volatile content last, and never re-render or reorder the prefix. Reordering invalidates every page after the change — the difference between a 5 ms turn and a 4-minute one. Largest practical win in this document, and it is a harness rule, not code. |
| **MTP union fetch** | 20.81% fewer expert bytes | Already measured by TQF over 5,080 real pairs. Make it an explicit scheduler rule: per layer, fetch `union(route(t), route(draft))` once, not twice. |
| **Content-defined page boundaries** | at most 255 tokens saved per fork | **Rejected.** Fixed 256-token pages waste at most 1.3 MB at a fork point, and variable-length pages need an index and a second hash. Not worth it. |
| **L3 as a second cache tier** | 1.5% coverage | **Rejected.** See above. |

Two more worth building later, once the engine runs: **constrained decoding** for tool calls (a JSON-schema mask turns a 200-token tool call into 120, and decode steps are 7 ms each), and **snapshot-on-turn-boundary**, which the append-only design makes a 5 ms operation.
