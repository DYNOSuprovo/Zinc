# 06 — The 30-minute translation run

**Status 2026-12-07: not built.** The built conversion is `zn calib` then `zn quant --bitplane` (no teacher walk, rotation, GPTQ, QAT or autotune), then `zn kld` and the quality gate `zn gate` (docs/04) by hand; it writes the 12.97 GiB experts file, KL 0.108, which fails the gate. `zn setup` (= `zn wizard`) runs pull, then `quant --gptq --bitplane` over a built-in calibration text; it does not run `calib`. `zn zir build` then packs the result into a ZIR package (docs/23) so others can skip the conversion; not yet built from the real model. Nothing escalates to QAT on a gate failure. Kept as the plan if QAT is ever needed.

Constraint: **under 30 minutes, on this machine, watched live, no cloud.** This document supersedes the first version, which contained a scheduling error — see `10-corrections.md`.

## The key structural problem, and its fix

Block-wise training needs each block's **input**, which is the *previous teacher block's output*. So "stream block *i*, train block *i*" is not possible: by the time you reach block 30 you have either replayed the teacher 30 times (hours) or cached 40 activation tensors (246 GB for 1.5M tokens, which does not fit on disk).

**The fix is chunk-major order.** Break the calibration set into 4 chunks of 250K tokens. Within a chunk, walk the teacher blocks in order, and after each teacher block, train the matching student block using the buffer you are already holding:

```
for chunk in 1..4:
    x = embeddings(chunk)                        # ~1 GB bf16 (2 GB fp32)
    for block in 0..39:
        y = teacher_block(x)                     # streamed from NVMe, then discarded
        if chunk == 1: gptq_init(block, x)       # one-time initialisation
        if chunk == 1: collect_hessian(block, x)
        qat_train(block, x, target=y)            # 201M params, expert group of 64
        x = y                                    # becomes the next block's input
```

Two buffers of 1 GB each, one teacher block of 1.6 GB, one student group of 3.9 GB in VRAM. Peak RAM during the pass: ~6 GB. Peak VRAM: ~4.5 GB plus the 2 GB of displays.

Cost of the teacher walk: **113 GB of weights read per chunk × 4 = 452 GB** from NVMe. At 5 GB/s that is 90 seconds, hiding under 3.7 minutes of teacher math.

That is the whole trick. It is why 30 minutes is possible and 90 is not.

## The schedule (1M calibration tokens, 20 TFLOPS effective)

| # | Stage | What happens | FLOPs | Time |
|---|---|---|---|---|
| 0 | Preflight | verify BF16 hashes, measure DDR5/PCIe/VRAM, check free RAM tier | — | 0:30 |
| 1 | Rotation | 2048-point FWHT, folded into adjacent weights | — | 0:04 |
| 2 | Teacher + GPTQ + allocation | 4 chunks × 40 blocks; Hessians, per-expert KLD, knapsack on chunk 1 | 4.4 PFLOP | 3:40 |
| 3 | Repack | bitplane (experts), nibble (`down_proj`), bundled (trunk), checksums | — | 1:15 |
| 4 | Autotune | 10 kernels × 12 tile shapes, oracle-diffed | 0.3 PFLOP | 3:00 |
| 5 | **Fast gate** | KLD, top-1/5, p99 on 100K held-out tokens | 0.2 PFLOP | 2:30 |
| | **Default total (no training)** | | | **≈ 10:59** |
| | I/O and slack | 113 GB NVMe teacher, 16.1 GB pack writes | | +1:00 |
| | **Wall clock** | | | **12–14 min** |

### Escalation, only if the gate fails

| # | Stage | What happens | FLOPs | Time |
|---|---|---|---|---|
| E1 | Block QAT | same 4-chunk walk, KL to teacher block output, STE, rank-8 compensators | 6.8 PFLOP | 5:40 |
| E2 | Scale refit | end-to-end, scales only, exact gradients | 4.5 PFLOP | 3:50 |
| | **Adds to the run** | | | **≈ 9:30** |
| | **Escalated wall clock** | | | **22–27 min** |

Stages 2 and E1 share the same chunk-major walk, so the teacher is read once per chunk, not once per stage. The 30-minute promise holds even in the worst case — but the default run is half of it.

## Verification is a separate step (~15 min)

The first version of this doc folded a 1M-token needle test into the gate and budgeted 3 minutes for it. That is impossible: prefilling 1M tokens takes ~3 minutes *once*, so a 5-repetition needle test at 1M alone costs 15 minutes.

So the run is split:

| Step | Time | What it proves |
|---|---|---|
| **Translation** | ~13 min (22 if escalated) | the pack is built and is not obviously broken |
| **Verification** | ~15 min | the pack actually holds up |
| **Install** | instant | the pack is promoted and the old one kept as rollback |

Verification runs immediately after, unattended, and the pack is *provisional* until it passes. If you want to watch one thing, watch translation; verification is a progress bar over two needle sweeps and a 20-step agentic trace.

## Knobs

| Mode | Cal tokens | Translation | Escalation if gate fails | Expected KLD |
|---|---|---|---|---|
| slim | 500K | ~8 min | +8 min | 0.050 |
| **default** | **1M** | **~13 min** | **+9:30** | **0.045–0.055** |
| max | 4M | ~40 min | +30 min | 0.036 |
| recert | inherited | ~8 min | — | unchanged |

`recert` = repack + autotune + gate, no training. Run it after any CPU, driver, or kernel change; it re-proves the pack against the machine without redoing the work.

## Progress, live

One screen, updated in place: stage, block counter, elapsed, ETA, and the running KLD after stage 2 (PTQ) and, if escalated, after E1 (QAT) and E2 (scale refit). Those numbers are the only ones worth watching — they tell you within ten minutes whether the run is going to pass.

Abort conditions:

- If escalated to E1 (QAT), KLD after E1 is not meaningfully better than after stage 2 (PTQ) → the rotation, group size, or STE learning rate is wrong; stop and report.
- Free RAM drops below the L0 threshold mid-run → stop before swap is touched.
- GPU clocks fall below 80% of sustained for more than 2 minutes → warn, continue, extend ETA.

## Safety

- **Never overwrite the live pack.** Write `quarry.qpk.new`, fsync, verify checksums, atomic rename.
- **Never install a failing pack.** The gate is an `if`.
- **Resumable.** Per-block checkpoint markers; a crash at block 27 resumes at 27.
- **Reproducible.** Seed, corpus hash, and pinned bit table all in the pack header (device-neutral; hardware fingerprint and autotune live in `<pack>.qprof`). Same inputs → byte-identical pack.

## Disk

| Item | Size |
|---|---|
| BF16 teacher | 113 GB |
| Two activation buffers | 2 GB |
| New pack | 16.1 GB |
| Previous pack (rollback) | 16.1 GB |
| **Peak** | **~148 GB** |

~241 GB free is enough for one rollback pack. The second-oldest is deleted after a successful install.

## What can still blow the budget

| Risk | Effect | Mitigation |
|---|---|---|
| Thermal throttle on the 3070 Ti | +20–30% on stages 2, E1, E2 | log clocks in preflight, warn first |
| DDR5 at 4800 instead of 6000 | +18% on stages 2, 4, 5 | preflight triad test |
| Expert group of 64 too large | OOM on E1 (QAT) | auto-shrink to 32, +8% time |
| Teacher on a slow external disk | +40 min | refuse to start unless local NVMe |
| Browser holding 2.5+ GB VRAM | OOM on E1 (QAT) | preflight reserves; ask you to close it |
| Swap already in use | everything | abort at preflight with the tier table |
