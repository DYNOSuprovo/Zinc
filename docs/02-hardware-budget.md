# 02 — Hardware and budget

**Status 2026-12-09:** the tier, RAM and VRAM tables below are the pre-code plan. What runs: 12.97 GiB bitplane experts in RAM (copied into anonymous memory when they cannot be locked and MemAvailable holds the file + 4 GB), BF16 KV (20 KiB a token; NVFP4 opt-in, 592 bytes a token and layer instead of 2048), trunk in VRAM as bf16 or int8 (the desktop holds ~2.7 GB), a small VRAM expert cache in what VRAM is left (3–4 experts a layer here, `21`). No tiers, no pack; the MTP head (1.7 GB, `zn pull --mtp`) is optional and runs on the CPU. Measured night of 2026-12-08/09 (RTX 3070 Ti 8 GB + Ryzen 9700X + 30 GB DDR5, median of 3): short-context decode chat 84-88, code 82-85, prose 91-97 tok/s; agentic coding runs median 62-64 tok/s; prefill ~2,600 tok/s at 8K. (Supersedes 2026-12-06: decode best 30.9 tok/s, prefill 65 tok/s at 1,275 tokens, `10` C33–C37.)

## The machine

| Component | Detail | Consequence |
|---|---|---|
| CPU | Ryzen 7 9700X, 8C/16T, Zen 5, ~5.5 GHz boost, 32 MiB L3 | Full-width 512-bit AVX-512 (unlike Zen 4's double-pumped units). `vpermt2w`, `vpdpbusd`, VBMI2, AVX-512 BF16, and F16C are present (no AVX-512 FP16; fp16 scales convert via `vcvtph2ps`). |
| RAM | 32 GB DDR5 (30 GiB usable), now DDR5-6000 CL30 | **The binding constraint. See the warning below.** Measured 44–49 GB/s at 4800 (`10` C32); not re-measured at 6000. |
| GPU | RTX 3070 Ti, 8 GB GDDR6X, 608 GB/s | 8 GB total, and three displays take ~2 GB before anything loads — **measured 3.31 GiB** |
| Displays | 2 × 1440p @ 240 Hz + 1 × 1080p @ 100 Hz | ~2.0 GB VRAM estimated; rising with browser tabs. |
| Disk | 1.9 TB NVMe, ~241 GB free on `/home` | BF16 teacher is 113 GB. Fits, with ~110 GB to spare. |
| OS | CachyOS, Linux 7.3.7 | `-Dcpu=native` is safe: the binary never leaves this machine. |

Every hardware row above was re-confirmed on **2026-12-04** (`lscpu`, `nvidia-smi`, `df -h`).

## ⛔ The RAM warning — read this first, it currently fails

Re-measured **2026-12-04**, before any of this design had code:

```
Mem:   30 GiB total,  18 GiB used,  11 GiB available
Swap:  30 GiB zram,   16 GiB USED      <- /dev/zram0, prio 100
GPU:   8192 MiB total,  3314 MiB already in use
Disk:  241 GB free
```

Two failures at once:

1. **16 GiB of swap is live.** By the failure matrix in `docs/18` (condition 2) and the refusal contract in `docs/16`, that is an immediate exit-2 refusal. Paging a 16 GB weight pack turns 7 ms into seconds and looks like a kernel bug.
2. **11 GiB available is tier L3**, which the table below declares unacceptable and `19` lists as a project kill criterion at M0.

So today the answer to "which tier are we building for" is *none of them*. The cause is almost certainly a runaway process or a bloated browser, not the desktop itself — 16 GiB in zram means something allocated far more than fits and got compressed rather than killed. Find it:

```
ps -eo rss,pid,comm --sort=-rss | head -20   # who holds the RAM
zramctl                                     # how much real RAM zram occupies
smem -rs uss | head                         # USS if installed; RSS double-counts shared pages
systemd-cgtop -m --depth=3                  # or: which cgroup is growing
```

Then re-measure after a normal working day and pick a tier. *(Superseded 2026-12-06: no tiers were built; the engine runs on the busy desktop and pays in page faults, `09` item 1.)*

| Tier | Free RAM | Config | Decode |
|---|---|---|---|
| **L0** | ≥ 28 GB | full **1M ctx**: 16.1 GB pack, 4-bit KV (5.7 GB), 3 GB engram cache (the 2.2 GB expert cache is VRAM, see the VRAM map) | 51 tok/s uncached → **76 at 55% hit** (at DDR5 6000 MT/s) |
| **L0-768K** | 26–28 GB | **768K ctx**: 16.1 GB pack, **4-bit KV** (4.3 GB), 3 GB engram cache | preserves 4-bit KV quality without risking 2-bit cliff |
| **L0-512K** | 24–26 GB | **512K ctx**: 16.1 GB pack, **4-bit KV** (2.9 GB), 3 GB engram cache (or 1M ctx w/o engram cache) | preserves 4-bit KV quality |
| **L1** | 22–24 GB | **512K ctx** w/o engram cache (saves 3.0 GB) — or 1M ctx with 2-bit KV (behind flag) | 4-bit KV preferred over 2-bit KV |
| **L2** | 20–22 GB | cold experts to 2 bits, `down_proj` to 3.5 (pack ~12.5), 512K 4-bit KV, no engram cache | quality −1 tier |
| **L3** | < 20 GB | does not fit. Offloading experts to NVMe costs 100 ms/token. **← measured with Steam+Blender+Chromium+Discord open** | unacceptable |

> **2026-12-04 live diagnosis:** The 18 GiB zram swap is not a leak — it is a heavy multi-app desktop (`chromium` ~4+ GiB across tabs, `steam` + `steamwebhelper`, `blender`, `swiftly-jellyfin`, `Discord`, `plasmashell`/`kwin_wayland`, `ghostty`). Closing Blender/Steam/Jellyfin/extra tabs moves the box into L0/L0-512K. Also confirmed: DDR5 is currently at **4800 MT/s** (measured 44–49 GB/s) and will be switched to **6000 MT/s** (EXPO), restoring the 65–70 GB/s target. At runtime, `qwen4` requests `nice -10` (best-effort) so decode threads keep priority over background desktop noise.

The decode column quotes the range from `07`, not a point: the number is a function of expert-cache hit rate, which is unmeasured. An earlier version of this table said a flat "45–55", which matched neither the uncached floor (51) nor the design point (76).

At L1 and below, the 4-bit KV promise is broken and the retrieval gate must be re-run at 2 bits. That is the real cost of a heavy desktop.

## The RAM equation at L0 (1M context)

```
32.0  total
-2.0  OS + desktop + shell
-1.5  runtime, scratch, allocator slack
-5.7  context memory (4-bit KV 5.37 + indexer 0.25 + window 0.08 + GDN state 0.03)
-3.0  engram hot-row cache
----
 19.8 available for weights
-16.1 pack
----
  3.7 spare
```

## The VRAM map (8 GB, three displays)

| Item | GB | Why it is there |
|---|---|---|
| Displays + compositor | 2.0 est., **3.31 measured** | 2×1440p240 + 1080p100 plus whatever the desktop session holds. Measured 2026-12-04 on an idle-ish session; rises with browser tabs. |
| Trunk (attention, GDN, router, shared expert) | 0.94 (built: 4.3 GiB of bf16 per-token weights incl. `lm_head`, int8 when it does not fit) | Runs every token; latency-critical |
| `lm_head` | 0.38 | 381 MB read per token; on CPU it would cost 5.4 ms |
| MTP head | 1.0 | Speculative decoding, ~1.3× decode. *Built differently (2026-12-07): the base model's head, fetched by `zn pull --mtp`, drafts on the CPU when `--mtp` is given; nothing in VRAM; speed unmeasured.* |
| Indexer superkeys (2-bit, 1M tokens, 4-token blocks) | 0.08 | Scanned every token; in VRAM the scan is 0.13 ms |
| Recent-KV window (fp16, 4K tokens) | 0.08 | Exact attention for the tail |
| Activations / workspace | 0.6 | Chunked prefill, kernel scratch |
| **Expert cache** | **2.2** (built small: what VRAM is left, 3–4 experts a layer here) | ~1,600 experts at 3.5 bits = 15.6% of the pool. See below. |
| **Total** | **7.28** (8.59 at measured display usage) | |
| **Spare** | **0.72** (negative on this box) | Thin on purpose. The cache auto-shrinks to 1.5 GB if preflight finds the desktop using more than 2.1 GB — and it measured **3.31 GB**, so on today's machine the cache would land at its floor or disable itself. This is the whole reason preflight sizes the cache instead of the doc doing it. |

### Why the expert cache is back

*2026-12-07: built (`xcache.zig`), sized from free VRAM. On this desktop it holds 3–4 experts a layer and serves 14–22% of expert uses, with no speedup above the page-fault noise (`21`). Routing is concentrated (`09` item 3).* Earlier note: not built, no VRAM left after the trunk.

The first draft of this doc called a VRAM expert cache worthless, assuming uniform routing: 2 GB holds 36 of 256 experts per layer, 14% of calls, not worth the split dispatch.

That assumption was wrong, and TurboQwenFare measured it: a **1 GiB** cache at 4.5 bits (620 experts, 6% of the pool) hit **45–50%** on a real 128-token greedy trace. Routing is heavily skewed by topic, and a coding session is one topic.

Redo it for 2.2 GB at 3.5 bits (~1,600 experts, 15.6% of the pool): **50–60% hit** is the defensible estimate. That is 2.8 ms of the 6.3 ms expert path moved from DDR5 to VRAM, and it is the largest single lever in the design (`07`, `12`).

Their own Phase 20 measured GPU-resident experts at 0.96× — no win — but that was Metal, where the GPU shares memory with the CPU. On a discrete card the hit is served at 608 GB/s instead of 70 GB/s. **The negative does not transfer.**

Risk: 7.28 of 8 GB leaves little room for a browser with many tabs, and the measured 3.31 GB of desktop usage says the estimate was optimistic by 1.3 GB. The cache is the first thing to shrink.

### The OS

CachyOS, Linux 7.3.7. `-Dcpu=native` is safe here *because the binary never leaves this machine* — that premise is what makes the own-format decision (`01` D1) affordable.

## Why expert *misses* do not run on the GPU

A token needs 320 routed experts × 3.146M parameters ≈ 1.01 G parameters ≈ **443 MB at 3.5 bits**. The ~55% that are resident in VRAM are computed on the GPU; the rest must come from somewhere.

| Path | Bandwidth | Time for 443 MB |
|---|---|---|
| GPU, weights over PCIe | 25 GB/s | **17.7 ms** → 56 tok/s ceiling |
| CPU, weights in DDR5 | 70 GB/s | **6.3 ms** → 158 tok/s ceiling |

The GPU's 608 GB/s is useless for data that has to cross PCIe first. This decides the architecture: experts live in RAM and the CPU multiplies them; the GPU holds what is small enough to be resident.

## Why prefill runs on the GPU

Prefill is compute-bound: 1M tokens × 2.2–3.8B active parameters × 2 FLOP ≈ 4.4–7.6 PFLOP (the release material counts ~3.8B including the four residual streams). The CPU at 1.8 T-MAC/s would take 20–35 minutes. The GPU at 20–25 TFLOPS takes **4–6 minutes**.

### The chunk-size result

Naive 2K-token chunks re-read the whole 16.1 GB pack once per chunk: 512 passes × 16.1 GB = 8.2 TB = 5.5 minutes of pure copying.

| Chunk | Passes | Weight traffic | Copy time at 25 GB/s |
|---|---|---|---|
| 2,048 | 512 | 8.2 TB | 5.5 min |
| 8,192 | 128 | 2.1 TB | 84 s |
| **16,384** | **64** | **1.0 TB** | **41 s** |
| 32,768 | 32 | 0.5 TB | 21 s (workspace-limited) |

**Planned: 16K chunks.** *Built: 512-token chunks with experts on the CPU, so no weight crosses PCIe per chunk (`10` C36).*

## What must be measured before any number is trusted

1. ~~`free -h` and swap state on a normal working day~~ **partly done 2026-12-04, and it failed**: 18 GiB used, 16 GiB swapped, tier L3. Still open: find the leak, then re-measure.
2. DDR5 triad bandwidth (expect 62–72 GB/s at 6000 MT/s; 4800 measured 44–49). Re-measure at 6000.
3. ~~PCIe 4.0 pinned-memory copy~~ measured 26.5 GB/s (`10` C32).
4. ~~Actual VRAM used with all three displays plus a real browser~~ **measured 3.31 GiB**; still open: repeat with a browser actually open, since that is the case the cache has to survive.
5. Expert-hit histogram: run 1M tokens of your corpus through the router, count per-expert use per layer.
6. ~~Which memory clock the DIMMs run at~~ DDR5-6000 CL30 (2026-12-06).
