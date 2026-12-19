# 07 — Runtime throughput

Target: **30–50 tokens/second at 1M context.** With the VRAM expert cache working (`12`), the design point is higher — but the cache's hit rate is an assumption until the replay harness measures it, so this document gives the whole curve, not one number.

**Measured night of 2026-12-08/09** (RTX 3070 Ti 8 GB + Ryzen 9700X + 30 GB DDR5, median of 3): short-context decode chat **84-88 tok/s**, code **82-85**, prose **91-97**; agentic coding runs median **62-64 tok/s**; prefill **~2,600 tok/s at 8K**. Earlier (**2026-12-06**, short context, bitplane experts): decode best **30.9 tok/s**; on the loaded desktop 10–29 with the experts copied into anonymous RAM, 4–8 file-mapped (expert pages dropped and faulted back); GPU kernels ~13 ms a token (`ZINC_GPU_PROF=1`); prefill **65 tok/s** at 1,275 tokens. Decode keeps the trunk in VRAM (`devstep.zig`, ~78 round trips a token, was ~330); attention core, PLE and routed experts run on the CPU. Experts are DRAM-bound. Everything below is the pre-code model.

**Status 2026-12-09:** the figures above are the latest real-model timings (superseding the 2026-12-07 note). Built since, measured only in benchmarks: the VRAM expert cache, a small split dispatch (3–4 experts a layer here, 14–22% of expert uses, no speedup above the noise, `21`); MTP drafting, opt-in (`--mtp FILE`, depth `--spec N`), greedy output identical to plain decoding, acceptance and speed unmeasured; prefill pieces: batched CPU expert GEMM (`zn bench experts`: 1.75–1.8x at 8 threads), tiled int8 GPU GEMM (4–9x a matrix, `zn bench gpu`), chunk-parallel GDN (512 tokens x 32 heads 1.28 -> 0.60 ms), tiled prefill indexer (127 -> 6.85 ms a 512-token chunk at 8192 groups). The GPU GEMM, GDN and indexer changes have switches back to the old path (`ZINC_NO_GEMM`, `ZINC_GDN_SEQ`, `ZINC_IDX_SEQ`, `16` §0).

## The split

Per layer, the router's 8 experts are partitioned by where they live:

- **hits** are resident in the 2.2 GB VRAM expert cache → one batched grouped GEMM on the GPU
- **misses** stream from the 16.1 GB pack in host DRAM → the CPU's bitplane GEMV

Both depend only on the router output, so they run **concurrently**. The critical path is `max(GPU hits, CPU misses)`, not the sum. This is the one overlap their measurements endorse (coarse, layer-granular, not per-expert).

## The per-token bill at 1M, 55% cache hit

*Estimate. The cache built (2026-12-06) holds 3–4 experts a layer here, not 40; no 1M run.*

| Work | Where | Bytes | Time |
|---|---|---|---|
| 144 expert misses | CPU → DDR5 @70 GB/s | 199 MB | **2.84 ms** |
| 176 expert hits | GPU → VRAM @608 GB/s | 243 MB | 0.40 ms (hidden) |
| CPU↔GPU handoff | PCIe | 40 × 4 KB | 0.50 ms |
| Thread barriers | — | 40 × 2 | 0.30 ms |
| Trunk, `lm_head`, indexer, attention | GPU resident | 1.40 GB | 2.36 ms |
| MTP, amortised (1.3×) | GPU | 1.0 GB | 1.26 ms |
| **Serial total** | | | **7.26 ms → 138 tok/s floor** |
| **Realistic ×0.55** | | | **76 tok/s** |

## The curve

| VRAM cache hit rate | CPU misses | Critical path | Floor | Realistic |
|---|---|---|---|---|
| 0% (cache off) | 320 | 10.72 ms | 93 tok/s | **51** |
| 40% | 192 | 8.21 ms | 122 | **67** |
| **55% (design point)** | **144** | **7.26 ms** | **138** | **76** |
| 70% | 96 | 6.31 ms | 158 | **87** |

The 55% is not invented: their real 128-token trace measured **45–50%** with a **1 GiB** cache at 4.5 bits, holding 6% of the expert pool. Ours is 2.2 GB at 3.5 bits, holding ~16% of the pool, on a longer session. It should be better; it has not been measured on Qwen4 yet.

At 32K context the indexer and attention shrink to nothing: **~7.0 ms → 78 tok/s realistic.**

## Where the time goes, and what it means

At 55% hit the CPU still owns the critical path (2.84 of 7.26 ms). The GPU is idle almost half the time. That is the correct shape for this machine: DRAM is the scarce resource, VRAM is a cache, and PCIe is only used for misses and handoffs.

The remaining big lever is not a kernel — it is **raising the hit rate**. Every 10 points of hit rate is ~0.6 ms, which is more than all the transfer work in `11` combined.

Ways to raise it, in order of evidence:

1. **Longer sessions** — locality is temporal; the cache warms.
2. **Warm-start from the previous session's trace** (2.2 GB over PCIe = 88 ms at boot).
3. **A larger cache** — the only knob that costs something else (MTP at 3 bits frees 0.25 GB; the desktop is using 2.0).
4. **Admission policy** — LRU, per their measurement (36% fewer bytes than LFU).

## Prefill

*Estimate. Built: 512-token chunks, trunk batched on the GPU, GDN recurrence on the GPU, experts on the CPU; 65 tok/s at 1,275 tokens. Newer than that run and not yet timed on the real model: the tiled int8 GEMM, chunk-parallel GDN, batched CPU expert GEMM and the tiled indexer (status above). No 1M run.*

| Quantity | Value |
|---|---|
| Active parameters per token | ~2.2B routed+trunk, up to 3.8B per the release material |
| Compute for 1M tokens | 4.4–7.6 PFLOP |
| At 20–25 TFLOPS | 176–380 s |
| Weight traffic (64 passes × 16.1 GB) | 1.0 TB → 41 s at 25 GB/s PCIe, overlapped |
| **Time to first token at 1M** | **4–6 minutes** |
| At 256K | ~60 s |
| At 32K | ~8 s |
| At 4K | < 1 s |

The range is honest: the active-parameter count in the release material includes four residual streams and the PLE lookup, which do not all scale with tokens. Measure it before promising 3 minutes.

**Prefill bypasses the expert cache** — a 16K chunk touches every expert, so residency is irrelevant and dedup is automatic (each expert read once, reused by ~570 rows).

## The floor

With zero cache, 443 MB of expert weights must cross a 70 GB/s bus: the bus alone gives a 6.3 ms floor (~158 tok/s); with the rest of the serial budget, **93 tok/s is the ceiling**. The cache breaks that ceiling by serving part of the traffic from VRAM, which is why hit rate — not kernel quality — is the variable worth optimising.

## MTP drafts (2026-12-07)

A draft costs the head's one layer plus its lm_head. Built since: the lm_head covers only a 32K draft vocabulary (`<head>.vocab`, made from token counts plus the added tokens; `ZINC_DRAFT_VOCAB=N`, `0` for the whole vocabulary; verification is unchanged, so output is exact), and the head's routed experts can live in VRAM (one resident layer, ~0.39 GiB, `mtp_x.zig`; the plan reserves them beside the mirror's first 16K tokens when MTP is asked for, ahead of the mirror's rest, but never at the cost of the expert cache's floor (min_slots a layer): on the 8 GB card (4.4 GiB free) they stay on the host, the cache keeps its 512 MB and the mirror cap falls short of its full size but stays past 32K tokens, and the plan line says "(its experts on the host)". Where they fit past that floor they are taken (16 GB cards, the 5.7 GiB-free card). Planned VRAM is taken at load and held (re-taken each round while there is room); an unplanned plan (no room, or `ZINC_MTP_XHOST=1`) creates no Hold at all: the experts stay on the host and never ask the cache or the mirror for room. With a plan only via a bench/test (no startup plan), the measured hold decides: taken once rounds draft, given back after 128 rounds with only Depth's probes drafting, or when held is not 5% faster per head entry than the CPU's 4-bit rows. `zn bench mtp` (random weights, 3070 Ti, two runs while other agents kept the GPU ~70% busy, so noisy):

| | a draft | a feed (cut back + entry) |
|---|---|---|
| before: 4-bit experts on the CPU, full lm_head | 1.71-3.02 ms | 0.85-1.66 ms |
| 32K vocabulary, 4-bit experts on the CPU | 0.66-0.76 ms | 0.56-0.69 ms |
| 32K vocabulary, experts in VRAM | 0.58-0.69 ms (1.20 in one loaded run) | 0.47-0.76 ms |

The vocabulary saves ~1.0 ms a draft (the int8 lm_head's 0.5 GB read). Once it is small, the CPU's 8 experts cost ~0.27 ms in those runs — but a later debug measurement on the 3070 Ti put a draft at 17.6 ms with 15.9 ms of it in the CPU's routed experts (0.6 ms in GPU calls), proportions a release re-check must confirm; on that reading VRAM saves most of a draft, which is why the plan now reserves it ahead of the mirror's rest.

Modelled tok/s (spec_cost, constant acceptance p, best depth; plain step 18.9 ms at 8 GB, 14.4 ms at 16 GB from 70% expert uses in VRAM, same trunk):

| p | 8 GB before | 8 GB after | 16 GB before | 16 GB after |
|---|---|---|---|---|
| 0.60 | 58 | 63 | 77 | 89 |
| 0.75 | 67 | 75 | 89 | 107 |
| 0.90 | 86 | 103 | 114 | 148 |

Plain: 53 and 70. Real chained acceptance falls with depth, so these are upper bounds.

### Real model, 8 GB (2026-12-08, measured)

The runner's 3070 Ti (5.5-5.7 GiB free, bf16 trunk, no expert cache), the untuned head, load ~8 from other jobs. The plan used to give the mirror all the room after the trunk, so the head drafted on the host; it now comes before the mirror (`placement.zig`; the mirror fell from ~33K to 23-30K tokens).

| `zn mtp-accept`, tools/gate/code.txt, 2000 tokens | before (host) | after (its own device step) |
|---|---|---|
| a draft, cut backs included | 9.12 ms | 0.65 ms (host norms 0.03, routed experts on the CPU 0.24, GPU calls 0.35; 2 trips) |
| accepted, drafts 1..8 given the ones before | 78.4 / 79.8 / 80.2 / 81.8 % | 78.5 / 79.8 / 80.3 / 81.8 / 79.9 / 79.3 / 77.3 / 76.9 % |
| tokens a round at depth 1 / 2 / 4 / 6 / 8 | | 1.79 / 2.41 / 3.33 / 3.92 / 4.27 |

`zn gen --user "Write a Python LRU cache with tests" --max-tokens 400`, tok/s, three runs interleaved in one hold of the lock (median, runs):

| | measured | modelled (spec_cost with the runs' round times, p = 0.8) |
|---|---|---|
| plain (`--spec 0`) | 47.6 (46.9, 47.6, 49.1) | 48.5 |
| prompt lookup (default) | 47.6 (46.0, 47.6, 48.9) | |
| lookup + token recycling | 46.8 (46.4, 47.1; a third run planned the tiered trunk) | |
| MTP, adaptive depth up to 4 | 49.0 (48.5, 49.5; warm-up run 51.1; a third, discarded: the first tiered-trunk run, writing that trunk's cache as it went, 89 ms of host time a round: 19.3) | 55 at depth 2-3 |
| MTP, up to 6 | 50.0 (49.8, 50.0, 51.0) | |
| MTP + lookup branch (`ZINC_SPEC_TREE=1`) | 49.1 (44.4, 49.7, 49.1) | |

A head entry costs 0.7-0.8 ms in gen (1.0-2.2 ms of head a round, drafts and the accepted tokens' feeds). What bounds MTP here is verify: a round of 1 / 2 / 3 / 4 / 5 rows took ~21 / 35 / 42 / 49 / 55 ms. The second row costs ~15 ms where each later one costs ~6: all experts are on the CPU (a 2.6-row round read 596 distinct CPU experts against a step's 320, 16.4 ms of them) and the round's GPU calls took 15.4 ms against the step's ~9. The adaptive depth (and spec_pick's cuts) verified drafts on only 34-69% of rounds (1.4-1.9 tokens a round against mtp-accept's 3.3 at depth 4; chat replies accept less than code). On the reply itself (`mtp-accept --text` the gen output, 400 positions) the head accepts 69.0 / 64.9 / 62.6 / 58.0 / 53.9 % at drafts 1..5 (1.69 / 2.14 / 2.42 / 2.58 tokens a round at depth 1..4), against code's ~80.

Fixed depths against the adaptive one (`ZINC_SPEC_FIXED=1 --spec k`, the bf16 trunk pinned, two runs each, interleaved in one hold; load ~8):

| | tok/s | tokens a round |
|---|---|---|
| plain | 41.9, 49.6 | 1 |
| fixed depth 1 | 49.6, 54.0 | 1.81 |
| fixed depth 2 | 56.2, 60.1 | 2.45 |
| fixed depth 3 | 54.5, 56.4 | 2.75 |
| fixed depth 4 | 52.9, 53.6 | 3.07 |
| adaptive up to 4 | 54.2, 54.9 | 1.54, 1.80 |
| adaptive, no expert-cost pick (`ZINC_SPEC_EVICT=0`) | 53.6, 56.8 | 1.93, 1.88 |

Where a verify round's time goes (ms a round, from the fixed runs' second repeat; plain from its own run, 400 tokens):

| rows | wall | routed experts (CPU) | distinct CPU experts | in GPU calls | rest |
|---|---|---|---|---|---|
| 1 (plain step) | 20.2 | 8.3 | 320 | 10.5 | ~1.5 |
| 2 | 31.5 | 14.1 | 505 | 14.0 | 3.4 |
| 3 | 37.1 | 17.7 | 660 | 15.7 | 3.8 |
| 5 | 51.1 | 25.1 | 925 | 21.2 | 4.8 |

A CPU expert costs ~0.027 ms and consecutive tokens share few (8 n^0.66 a layer, not spec_cost's n^0.6), so every row adds ~5-6 ms of experts; the round path also costs ~3.5 ms more GPU time and ~2 ms more host time than the device step at its second row. With no VRAM left for an expert cache at 8 GB, that is the bound on speculation here.

gen's verify cost table (one run, adaptive MTP, context under 4K) against spec_cost's bench-rig shape: 1 / 2 / 3 / 4 rows 21.9 / 32.0 / 40.3 / 52.1 ms measured, 18.9 / 24.1 / 28.6 / 32.7 modelled; 0.023 ms a CPU expert (fit). The shape assumes 20% of expert uses from VRAM and more overlap than this card sees. With the head's 32K lm_head rows now counted (MTP 0.21 GiB) and the bf16 trunk pinned, 5.3 GiB free left the main mirror 5K tokens: on this card the head comes at the cost of the mirror past a few thousand tokens of context.

Depth 2 is best, and the adaptive depth leaves ~5-10% of it. Likely (not shown): it starts every position at p = 0.5, and with a second row costing ~11-15 ms a deeper position only pays above ~0.55-0.6, so it stays shallow and learns deeper positions from one probe in 8 rounds; the `ZINC_SPEC_EVICT=0` runs do not separate Depth from spec_pick. `ZINC_SPEC_PRIOR=1` starts it at the chat reply's rates (`spec.mtp_prior`); not yet measured.

Not measured yet: the head before the mirror at long context (past the smaller mirror, attention layers go to the CPU: 37 against 50 tok/s at 8K in placement.zig's note, more than MTP gains here), the head's own mirror cap past a few hundred tokens, the low-rank head (`ZINC_MTP_LOWRANK`) and the runner-up branch (`ZINC_SPEC_SIBLING`) on the real model.

Greedy outputs of every speculative mode, prompt lookup included, part from plain decoding's within the first ~50 tokens at near ties (batched verify rounds logits differently, docs/16); plain runs match each other, and so do two runs at the same fixed depth. Free VRAM drifts by ~0.5 GiB with other GPU users and the plan then picks the tiered trunk; later runs pin `ZINC_GPU_WEIGHTS=bf16`.

### Measurement run (from the repo root; needs the box to itself, ~1.5 h, times estimated)

```
S=/home/brook/data/zinc-scratch/mtp; M=~/.zinc/models; mkdir -p $S
zn calib-gen --model $M/raw --out $S/chat.txt --tokens 30000            # ~20 min: chat and tool turns
zn mtp-accept --model $M/raw --mtp $M/mtp.safetensors --text tools/gate/code.txt --tokens 2000
#   (also prose, math, tools) -> "draft 1: NN% ... tokens a round at depth k", "head: X ms a draft"
zn mtp-tune --model $M/raw --mtp $M/mtp.safetensors --out $M/mtp-tuned.safetensors \
  --data $S/mtp.data --text $S/chat.txt --text ~/.zinc/calib.txt --text evals/coding/humaneval.jsonl \
  --text evals/math/gsm8k.jsonl --text src/cli/perf_long.txt --minutes 35
#   collection: ~16.5 KB a position into $S (a rerun resumes); "draft vocabulary ... covers NN%";
#   "acceptance before ... draft 1..4"; "step N: ... held-out top-1 NN% (best)"; early stop;
#   "acceptance after ..." (expect draft 1 up); writes mtp-tuned.safetensors and .vocab
zn mtp-accept --model $M/raw --mtp $M/mtp-tuned.safetensors --text tools/gate/code.txt --tokens 2000
zn gen --model $M/raw --mtp $M/mtp-tuned.safetensors --user "Write a Python LRU cache" --max-tokens 400
zn gen --model $M/raw --spec 0 --user "Write a Python LRU cache" --max-tokens 400   # plain
#   gen prints "depth: draft 1..4 accepted ..., X ms a draft" and tok/s
```

The gate texts are held out of the training text (calib-gen skips seeds that quote them); every 20th collected window is held out for early stopping. Training is CPU only: the 32K lm_head takes ~0.7 s of a 512-position step (ZINC_TIME_LM=1), so ~1 s a step, 1500 steps at most ~25 min (early stopping usually sooner). A changed text needs a new --data (a mismatching file is refused).

## What is worth doing later

| Optimisation | Gain | Cost |
|---|---|---|
| Raise hit rate 55% → 70% | +11 tok/s | more VRAM, warmer sessions |
| Zero-copy host ring (`11`) | −0.40 ms | one day |
| Batched expert GEMV on the CPU misses | −0.45 ms | kernel rewrite *(built for prefill only, 2026-12-07; decode splits each expert's rows in 2 tasks)* |
| CUDA graph replay | −0.25 ms | param updates per token *(built: one graph per run of launches between copies)* |

Explicitly not on the list: cross-layer prefetch (7% accuracy, +56% traffic — `12` R1), trace-shaped file layout (loses 16% at 4K — `12` R2), fine-grained expert pipelining (slower and changes output — `12` R3).

## What we do not claim

~~No kernel exists.~~ Kernels exist and decode is measured (above). The hit rate is borrowed from a different model on a different machine. The bandwidths are spec sheets. Preflight and the replay harness exist to replace all three with measurements before any of these numbers is a promise.
