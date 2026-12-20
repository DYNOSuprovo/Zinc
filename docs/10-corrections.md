# 10 — Corrections

A record of what was wrong in the first draft of these documents, found on re-derivation. Kept because a design you cannot audit is a design you cannot trust, and because several of these changed decisions rather than just numbers.

**Status 2026-12-07:** passes one to five correct the plan; the sixth (2026-12-06) records where the built engine differs, the seventh (2026-12-07) what was built since.

## Material — changed a decision or a headline claim

### C1. "The 8-level pack is smaller than uniform senary" — false

The first draft claimed uniform 6-level experts would total 17.0 GB and that the mixed 8/6/4-bit pack at 16.1 GB was therefore both smaller and better.

Arithmetic: 32.2B expert parameters × 2.667 bits / 8 = **10.74 GB**, not 14.36 GB. A uniform senary pack totals **13.4 GB** — it is 2.7 GB *smaller* than the mixed pack, not larger.

The mixed pack is still the right choice, but for the opposite reason: it is 2.7 GB *bigger* and spends that on 4-bit `down_proj` and 3-bit hot experts. The KV compression (10.5 → 5.4 GB) is what pays for it. Corrected in `03-quantization-format.md`, `01-decisions.md` (D5), and `README.md`.

### C2. Hot-expert VRAM cache — dud, removed

The first draft reserved the 2.7 GB spare VRAM for a hot-expert cache worth "+15–20% decode".

Arithmetic: 2 GB at 0.44 B/param holds ~1,440 experts; there are 10,240, spread as 256 per layer. The cache covers 36 of 256 per layer, i.e. 14% of expert calls under uniform routing — saving 0.9 ms while adding ~1.2 ms of CPU/GPU split dispatch. Net negative. Corrected in `02` and `07`; the spare VRAM is now explicitly headroom.

### C3. The gate could not fit in the 30-minute run

The first draft budgeted 3:08 for a gate that included needle tests at 256K and 1M. Prefilling 1M tokens takes ~3 minutes, and the test needs 5 repetitions — 15 minutes for that one line item.

Fix: split into **translation (~25 min, fast gate only)** and **verification (~15 min, needle sweeps + agentic trace)**. The pack is provisional until verification passes. Corrected in `06` and `04`.

## Material — wrong mechanism, right conclusion

### C4. The teacher pass was described as a single streaming walk

"Stream block *i*, train block *i*, discard" does not work: block *i*'s input is block *i−1*'s teacher output, so you would replay the teacher 39 times.

Fix: chunk-major order (4 chunks × 250K tokens), walking all 40 blocks per chunk and training each student block immediately after its teacher block. Costs 452 GB of teacher reads (4 × 113 GB), not 113 GB. Corrected in `06`.

### C5. Indexer size was 4× too large

The first draft counted 1,280 indexer values per token. The indexer key is 128 dimensions per **4-token block**, so it is 10 layers × 128 / 4 = **320 values per token**, and at 2 bits that is 80 MB at 1M context, not 320 MB. The scan is 0.13 ms, not 0.53 ms. Corrected in `02`, `05`, `07`.

### C6. Kernel throughput for the bitplane path

The first draft claimed 700 G-MAC/s per core for a 3-bitplane GEMV. That figure is the *lookup-table* kernel's throughput from the Zen 5 microbenchmark, not the bitplane kernel's.

Bitplane: three `vpdpbusd` per 64 weights, versus one for dense int8 → ~230 G-MAC/s per core. Still 11× faster than the memory bus needs, so the throughput conclusion is unchanged, but the number was wrong. Corrected in `07` and `08`.

## Minor

### C7. Sync accounting was 2.4× too pessimistic

The first draft assumed 30 µs per CPU↔GPU handoff, 40 layers, 1.2 ms. With pinned memory and one batched 4 KB transfer the round trip is ~12 µs, so ~0.5 ms total. This *raised* the predicted throughput.

### C8. Prefill compute was stated as 4.4 PFLOP and then timed at 25 TFLOPS inconsistently

4.4 PFLOP at 20 TFLOPS is 220 s, at 25 it is 176 s. The doc now states a range rather than a single number — and C11 later widened it again to 4–6 minutes once the active-parameter count was corrected.

### C9. Calibration default was 1.5M tokens but budgeted as if it were 1M

At 20 TFLOPS effective (the realistic figure with three displays attached), 1.5M tokens puts the run at 33–36 minutes — over the promise. Default is now **1M tokens, 22–27 min**, with the caveat that a heavy desktop pushes GPU clocks down and the honest number is a range.

## Second pass — after reading TurboQwenFare

### C10. The GPU expert cache is back, and C2 was wrong

C2 removed the VRAM expert cache using an arithmetic argument that assumed **uniform routing**: 2 GB holds 36 of 256 experts per layer, 14% of calls, not worth the dispatch.

TurboQwenFare's real 128-token route trace measured a **45–50% hit rate from a 1 GiB cache** holding only 6% of the expert pool. Routing is strongly skewed by topic, and a coding session is a single topic. Redone at 2.2 GB / 15.6% of the pool, 50–60% is the defensible estimate, worth ~2.8 ms of the 6.3 ms expert path.

Their Phase 20 measured GPU-resident experts at **0.96×** — no win — but that was Metal, where GPU and CPU share memory. On a discrete card the hit is served at 608 GB/s instead of 70 GB/s. The negative does not transfer.

**Decision reversed.** C2 is retained above as the audit trail, and `01` D18 records the reversal.

### C11. Prefill is 4–6 minutes, not 3–4

The release material (via TQF's port plan) says **~3.8B active parameters** and **four residual streams**, not the 2.2B I had assumed. 1M tokens then costs 4.4–7.6 PFLOP rather than a flat 4.4, and at 20–25 TFLOPS that is 176–380 s. The doc now states the range instead of a point.

### C12. QAT is no longer the default

I had made block QAT the centrepiece: *"the stage that turns 3.55-bit into behaves-like-4.5-bit"*, 11 minutes, mandatory. That over-prescribed training.

Mixed-precision PTQ alone reaches 6.90 PPL at **2.0 bpw** in the Q-Strata results. At 3.55 bpw with rotation, translation alone should land KLD 0.045–0.055 — which may well pass a 0.050 gate. QAT buys 20–30% of the remaining KL and costs half the engineering project.

The default run is now **12–14 minutes and does not train**; QAT plus scale refit (9:30) runs only if the gate fails. The 30-minute promise holds in the worst case.

### C13. Cross-layer prefetch removed from the optimisation list

`07` listed "expert prefetch by router probability, +5–10%" as a phase-2 win. TurboQwenFare measured it at **7% accuracy** for layer-to-layer prediction and **+56% total traffic** at production capacity. Removed from `07` and `11`, recorded as rejected in `01` and `12`.

## Third pass — backends, caching, and writing it down

### C14. The trace record size did not match its own arithmetic

`12` said "320 bytes per token (40 layers × 8 expert ids as u16)". 40 × 8 × 2 = **640**, not 320. The 320 figure is only correct with `u8` ids — which is also the right encoding, since 256 experts fit a byte exactly.

Fixed to `u8` with a `flags.bit1` escape hatch for a future model with more than 256 experts per layer. The consequence is good: 500 MB holds 1.6M type-A tokens, not 800K. Specified byte-for-byte in `14`.

### C15. `madvise(MADV_HUGEPAGE)` on the pack does nothing

`12` proposed huge pages for the pack via `MAP_HUGETLB` *or* `madvise(MADV_HUGEPAGE)`. The second does not work: transparent huge pages back **anonymous** memory, not file-backed page cache. The advice would have been silently ignored and the 0.5 ms TLB win would never have appeared — a classic no-op optimisation that looks done.

Fix: load the pack into anonymous memory and `MADV_COLLAPSE` it (3.2 s at startup). Two side benefits: the pack becomes un-evictable, which matters with 3.7 GiB spare, and the hardware prefetcher gets 2 MB runs. Corrected in `12` and specified in `17`.

### C16. "Bit allocation from the trace" contradicted D4

D4 allocates bits by measured KLD precisely because routing-frequency proxies were measured to make p99 KLD *worse* (0.44 → 0.49). A routing trace is a routing-frequency proxy. The idea as written would have undone a decision made on better evidence.

Fix: the trace weights the **calibration set** and tunes **cache quota** — both of which are free of quality risk — while KLD still chooses the widths. Recorded in `12` and D20.

### C17. Snapshot cost was 500× too high for every save after the first

`12` and D19 describe a snapshot as 5.3 GB written and restored. That is true once per session. Attention is causal, so a sealed KV page never changes, and a 2K-token turn appends **8 pages ≈ 11 MB** (~6 ms), not 5.3 GB.

The condition that makes it true is subtle and is now explicit: a page is sealed only when full (256 tokens = exactly two 128-token quantization groups), so no page can straddle a group and no appending turn can change a sealed page's bytes. The ragged tail lives in the fp16 window and is recomputed.

### C18. The "500 MB cache" was two different caches wearing one number

500 MB is the right size for the **routing trace** (1.6M tokens) and the wrong size for the **PLE row cache**, which needs 1–3 GB and already has 3 GB in the RAM budget. Both were being called "the cache". Separated in `12` and `14`.

### C19. "~1,600 experts" implied a global LRU; the quota has to be per layer

2.2 GB is 1,600 experts in aggregate, but a global LRU across all 10,240 can let two hot layers consume the entire cache and starve the other 38. Hit rate would then depend on which layer happened to run hot, which makes the throughput claim unfalsifiable.

Fix: a fixed per-layer quota (40 of 256 at L0) with LRU inside the layer, tuned per layer by replay and shipped in the profile. D24, `12`, `17`.

### C20. The autotune table belongs in the profile, not the pack header

`08` put the 40-byte autotune result "in the pack header". That makes the pack machine-specific, which contradicts the one property that makes a second backend cheap: the pack must be device-neutral.

Fix: `<pack>.qprof`, keyed by a device fingerprint, refused on mismatch (D22, `13`, `14`).

## Fourth pass — live machine measurement, 2026-12-04

Not errors in the reasoning. Errors in the assumptions about the box, found by running the commands instead of trusting the notes.

### C21. The RAM figures were a stale snapshot, and the truth is worse

Every doc quoted "17 GB in use, 13 GB in swap" as a caution. Measured now: **18 GiB used, 11 GiB available, and 16 GiB of a 30 GiB zram device actively swapped**. Two consequences:

- Tier L3 by the table in `02`, which `19` already names as an M0 kill criterion. The project currently does not fit its own machine.
- 16 GiB *in swap* is not "tight", it is condition 2 of the failure matrix in `18` — an immediate refusal.

The open question changed shape. It is no longer "is the desktop heavy?" but "what holds 16 GiB of compressed memory?" A leak is fixable; a habit is a hardware purchase.

### C22. The VRAM display estimate was 1.3 GB low

`02` budgeted 2.0 GiB for displays and built the 2.2 GiB expert cache on the arithmetic left over. Measured with nothing but a session running: **3.31 GiB of 8 GiB already in use**. Redone honestly, the cache lands at its 1.5 GiB floor or disables itself, and `07`'s 76 tok/s becomes the uncached 51 until preflight proves otherwise. No decision reversed — this is exactly what preflight-sizing (D22, `16`) was for — but the headline throughput number is now conditional rather than a design point.

### C23. Calibration size contradicted itself across three docs

D14 and `04` said 1.5M tokens; `06`'s schedule and knobs said 1M (4 × 250K); `04`'s chunk-major loop also said 4 chunks of 250K, which is 1M. C9 had already moved the default to 1M for the time budget and two documents never caught up. Settled at **1M default**, D14 amended, per-expert token count corrected to ~31K.

### C24. Two smaller self-contradictions inside single documents

- `12` §2 still claimed "the trace drives bit allocation", eight paragraphs above the section that resolves that into "trace weights calibration, KLD picks widths". Rewritten so the resolved reading is the only one stated.
- `12` gave the trace record as 320 bytes; `14` specifies 328 (320 bytes of ids plus token id and flags). `12` now says 328 and points at the spec.

Also corrected: `02`'s tier table quoted decode as a flat "45–55 tok/s", which matched neither `07`'s uncached floor (51) nor its design point (76).

## Fifth pass — pre-code spec audit, 2026-12-04

Found by auditing all 19 docs against each other and against live `lscpu` / `zramctl` output before writing M0–M2.

### C25. Dual-layout (`bitplane` + `bundled`) omitted +8.05 GB from the pack and RAM budget

`03`, `06`, `08` and `13` specified storing *both* `bitplane` and `bundled` views of the 21.5B expert `gate_proj` + `up_proj` weights, while budgeting only **8.05 GB** (a single 3-bit copy) and loading the full pack into anonymous RAM (`17`). Two views would make the pack **24.15 GB**, breaking L0 by −4.35 GB. Meanwhile, `06` line 39 still said "33 GB pack writes", a leftover from the double-copy calculation.

The premise for the duplicate view was also mathematically false: `03` and `08` claimed *"bitplanes would triple prefill PCIe traffic"*. Packed 3-bit bitplanes are three 1-bit planes = **48 bytes per 128 weights = exact 3.000 bpw** — identical wire size to bundled 3-bit, not 3×. (The 3× confusion came from conflating packed 1-bit planes in DRAM with unpacked 1-byte-per-bit masks inside AVX-512 registers.) On CUDA, a warp unpacks packed bitplanes directly in registers (`(p0 >> lane) & 1 | ...`) with fewer bit-shifts than cross-byte bundled 3-bit codes.

**Fix:** One layout per tensor class (packed bitplane for 2/3-bit experts, nibble for 4-bit `down_proj`/MTP, bundled for 6-bit dense). Pack stays 16.1 GB on disk and in RAM, and GPU cache uploads copy expert bytes verbatim. Corrected in `01` D13, `03`, `06`, `08`, and `13`.

### C26. Hardware fingerprint and cache prior still leaked into `.qpk` header

Even after C20 / D22 made `.qpk` device-neutral and moved machine metadata to `<pack>.qprof`, `03` line 80 and `06` line 93 still put `hardware fingerprint` in the pack header, and `12` line 55 still shipped the replay cache prior in the pack header. Cleaned up in all three docs.

### C27. Ryzen 7 9700X (Zen 5) does not have AVX-512 FP16

`02` and `08` claimed Zen 5 has AVX-512 FP16 (`BF16, FP16 all present`). Live `lscpu` confirms `avx512_bf16` and `f16c`, **not** `avx512_fp16`. Group scales in fp16 convert via `vcvtph2ps` (`f16c`) into fp32 accumulators — which is what exact reduction wants anyway. Corrected in `02` and `08`.

### C28. Packing and scale-metadata arithmetic errors in `03`

- `03` listed 8-level packing as `2 × 3-bit` per byte (which is 4.0 bpw with 2 wasted bits); fixed to `8 values per 3 bytes (3 bitplanes)` = 3.000 bpw.
- `03` described `fp16 with an 8-bit shared exponent` as `1.5 bytes per 128 weights` (2 + 1 = 3 bytes, not 1.5). Clarified to plain fp16 per 128 weights (**2 bytes = +0.125 bpw**, ~0.57 GB total), with an optional 512-weight fp16 super-scale + 128-weight uint8 sub-scale (1.5 bytes/128 = +0.094 bpw) if the 0.14 GB difference is ever needed.

### C29. Gate threshold, struct types, and stale numbers across `01`, `08`, `09`, `12`, `16`, `17`, `18`

- `16` set `p99_kld = 0.220` while `04` (canonical gate spec) sets `p99_kld ≤ 0.50` (hard fail `> 0.80`). Aligned `16` to `0.500`, and synced `16`'s exit-code table (0–10) with `18`.
- `17` declared `EngramCache.hash` as `HashMap(u32, u16)` (overflows at 65,535 vs 3.1M rows → `u32`), `Scheduler.route` as `[256]u16` for top-8 (`→ [8]u8` + `weights: [8]f32`), and merged per-thread accumulators with FP atomic adds (nondeterministic → deterministic post-barrier merge on thread 0, < 2 µs in L1).
- Remaining stale counts fixed: `360` → `320` routed experts (`01` D12, `08`); `indexer_scan2` `0.53 ms` → `0.13 ms` (`08`); `1.5M` → `1M` calibration tokens (`09`); `320` → `328` bytes and bit-allocation wording (`12` §2); `hit 58% (37/64)` → `(186/320)` (`18`).

### C30. Stale stage numbers in `06` after QAT became optional

`06` §Progress and §Risks still referenced "stage 3" and "stage 4" as QAT and scale refit (left over from before C12 moved QAT to E1 and scale refit to E2; stages 3–4 are now Repack and Autotune). Updated to `stage 2 / E1 / E2`.

### C31. Hardcoded thread affinity `[0,2,4,6,8,10,12,14]` pinned 2 threads per core on Ryzen 7 9700X

`14` and `16` assumed Intel-style adjacent SMT numbering `(0,1), (2,3), ...` and hardcoded `affinity = [0,2,4,6,8,10,12,14]`. Live `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` on this Ryzen 7 9700X shows siblings `(0,8), (1,9), ..., (7,15)` — so the hardcoded list put two threads on cores 0, 2, 4, 6 and left cores 1, 3, 5, 7 completely idle! Fixed in `14`, `16`, and the preflight probe (`src/preflight.zig`, `src/sys/hw_probe.c`; auto-discovered from `thread_siblings_list`, yielding `[0,1,2,3,4,5,6,7]`).

### C32. M0 live hardware measurements (2026-12-04): DDR5 < 50 GB/s, PCIe 26.5 GB/s, NVMe 4.75 GB/s

First real M0 `quarry preflight` run on this machine measured:
- **DDR5 triad (NT stores, 8 physical cores):** **48.5–49.1 GB/s**; **DDR5 pure read:** **44.2 GB/s** — below the 70 GB/s assumption and tripping the `< 50 GB/s` M0 kill criterion in `19` §7 (check `dmidecode -t memory` for 4800 MT/s JEDEC vs 6000 MT/s EXPO, or single-channel config).
- **PCIe H2D (pinned, 128 MiB):** **26.48 GB/s** (exceeds 25 GB/s assumption).
- **NVMe read (4 MiB seq, `O_DIRECT`):** **4.75 GB/s**, **231 GiB free** (matches estimate).
- **Huge pages:** 2 MiB THP available, `MADV_COLLAPSE` confirmed working.
- **ZRAM breakdown:** `18.05 GiB` swap in use is `/dev/zram0` holding **9.53 GiB of physical RAM** to compress `17.32 GiB` of swapped pages.

## Sixth pass — built and measured, 2026-12-06

The engine now runs the real checkpoint. Where it went another way than the plan, the measurement decides. Machine: 9700X, DDR5-6000 CL30, RTX 3070 Ti, 30 GB RAM with a busy desktop.

### C33. Experts: one uniform calibrated format, no pack, no allocation

Built: a bitplane experts file (`Q4ZB`, `bpx.zig`), gate_up 3-bit BP3 and down 4-bit Q4 in 128-weight groups, fitted scales weighted by `zn calib` importance. 12.97 GiB. KL **0.108** nats vs BF16 on `04` (511 positions), 86.5% same top token, ppl 6.357 vs 6.340. Earlier: 3-bit g64 calibrated 0.110, uncalibrated 0.132, 2-bit 0.394, 2/3 mixed 0.312. Per-vector int8 activations: harmless. No rotation, GPTQ, per-expert allocation, QAT or `.qpk` — the old pack pipeline is unused. KL 0.108 misses `04`'s 0.040 target; no gate enforces it.

### C34. KV is BF16, GDN state f32, trunk bf16 or int8

D8's 4-bit KV was not built: BF16, 20 KiB a token. GDN state is f32 (~60 MB), not BF16. The trunk goes to VRAM as bf16, or int8 with an f16 scale per 64 when bf16 does not fit (KL 0.114 vs 0.110); routers stay bf16 (D7). No 6-bit bundled layout.

### C35. Decode is DRAM- and fault-bound, not cache-bound

Trunk resident on the GPU (`devstep.zig`): ~78 round trips a token (was ~330), measured at 964ac0f; 6d7bade moved the attention projections to the GPU for ~20 fewer. Attention core and PLE still on the CPU. Routed experts on the CPU, BP3/Q4 kernels at 176–189 GMAC/s/core in L2 (estimate was 230), DRAM-bound in practice. Best **30.9 tok/s**; 12–31 with memory pressure (expert pages faulted back from disk). `mlock` of experts is built and needs a memlock limit. No VRAM expert cache (C10 stays unmeasured; `21`).

### C36. Prefill: small chunks, experts on the CPU

512-token layer-major chunks, batched GPU trunk, GDN recurrence on the GPU, bitplane experts per token on the CPU: **65 tok/s at 1,275 tokens** (3.7 the same morning). Not 16K chunks, not experts on the GPU.

### C37. PLE ("engram") read from the checkpoint, no row cache

Rows stay BF16 in the checkpoint mmap; `MADV_RANDOM` plus a row prefetch at step start took the PLE layer from 27 ms to ~1 ms a token. No 4-bit table, no 3 GB cache.

### C38. `serve` exists, against `16` §5

OpenAI chat, Anthropic messages and OpenAI Responses (Codex), threaded, keep-alives, resumable prefill, prompt snapshots in memory and on disk (`~/.zinc/cache`). Codex completed a real bug-fix session. Measured dead ends are in `21`.

## Seventh pass — built since, 2026-12-07

Unit-tested and benchmarked; real-model runs were paused, so none of this is timed on the real model (`22`). Where it changes a sixth-pass entry, that entry stays as it was written.

### C39. The gate exists, and the experts fail it

`zn gate` (docs/04) judges KL, top-1 and top-5 over held-out sets against `04`'s thresholds; exit 3 on a hard fail. The experts' KL 0.108 is over the 0.050 hard fail. C33's "no gate enforces it" is half true now: the gate reports it, nothing refuses to run on it.

### C40. KV: NVFP4 opt-in, pages shared

Against C34: BF16 stays the default, but `ZINC_KV=nvfp4` stores 592 bytes a token and layer instead of 2048 (tiny model: mean KL ~1e-3 vs BF16). KV rows are in 256-token refcounted pages; snapshots fork the page tables instead of copying (`05`).

### C41. A VRAM expert cache exists, small

Against C35's "no VRAM expert cache": `xcache.zig` holds 3–4 experts a layer in the VRAM the desktop leaves, 14–22% of expert uses, no speedup above the noise (`21`). C10 at the planned size stays unmeasured.

### C42. MTP drafts, opt-in

The base model's head (`zn pull --mtp`) drafts with `--mtp FILE`; greedy output identical to plain decoding; fed the prompt during prefill. Acceptance and speed unmeasured.

### C43. Images, packages, server limits

Image input end to end (vision tower on the CPU, stb_image, then Wuffs v0.4, M-RoPE, three APIs), waiting for `zn vision-check`. ZIR packages (docs/23) built and loaded on synthetic inputs. `serve` checks Host/Origin, caps connections at 64, has read and queue deadlines (408, 503/529) and an optional API key; sampling reseeds per request.

## Not errors, but unverified

- **All bandwidth figures.** DDR5 measured 44–49 GB/s at 4800 (C32); not re-measured at 6000.
- ~~**Expert-routing skew.** Assumed, never measured. Every VRAM placement decision depends on it.~~ Measured 2026-12-06 (`09` item 3): the busiest 10% of a layer's experts take 53% of its choices.
- **25 vs 20 TFLOPS for training.** 30% of the 3070 Ti's 87 TFLOPS dense peak is an assumption.
- **The 32 GB machine already using 17 GB.** Now measured (C21): worse, and the largest unaddressed risk in the whole design.
- **The 2.0 GB display estimate.** Now measured (C22): 3.31 GiB.
- **The 50–60% expert-cache hit rate.** Still unmeasured (2026-12-06). Borrowed from a different model on a different machine (Qwen3.6, 1 GiB, 128-token trace). It must be measured on Qwen4 with the replay harness before the 76 tok/s figure is quoted as a promise.
