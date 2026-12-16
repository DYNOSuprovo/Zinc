# 30 — Expert quantization research, December 2026

Goal: expert KL 0.0675 -> 0.040 without slower decode. This extends `24` section 2. Written
2026-12-07. Sections 1-5 are synthetic or a microbench. Section 6 is the real-model probe
(2026-12-08): tcqs7 is -21 to -22% on gate_up in all three layers, so it is being built.

The probe's new path (`--formats`, `--rotate`) has unit tests: `quantAlt` at 3 and 4 bits,
with and without tokens, and the tiny model for the rest. It has **never run end to end on a
real-shaped model**: the tiny model is 48 wide and refuses `--formats`. Tonight starts with a
smoke run for that reason.

## Summary

1. **The expert gemv is DRAM-bound at 8 threads.**
   - Every format below decodes cold at 51-64 GB/s on 8 threads (most runs 53-57), within
     run-to-run noise of the zen5 asm.
   - That was measured for kernels up to ~1.6x slower hot, gemv only. The batched gemm path
     (prefill, speculative verify) was not benched and is more compute-bound.
   - The earlier LUT verdict (`22`, "21% slower hot") looked only at 1 thread.
2. **Trellis (TCQ) in a GPTQ-compatible layout ("tcqs7") is the best candidate.**
   - The layout: 3 bits a weight, a 128-entry codebook, each 8x8 step of a tile a 64-weight
     tail-biting sequence, and GPTQ feedback every 8 columns with per-survivor feedback inside.
   - Error: -24% held-out output error on gate_up against GPTQ today, at the same 3.125 bpw.
   - Speed: its kernel ties the hand-written BP3 asm in all four cells (hot and cold, 1 and 8
     threads).
   - Compile cost: 6.7-6.9 s a gate_up on one thread (scalar Viterbi). For 10,240 experts that
     is ~2.4 h on 8 threads, against minutes today. **Vectorizing the Viterbi is a prerequisite.**
   - Synthetic only. The real-model probe decides.
3. **LUT levels (Lloyd-Max, one `vpshufb`) cost nothing on bits.**
   - Error: -10% on gate_up and **-21% on down** (Q4 -> Q4 + LUT).
   - Speed: tie in the cold 8-thread cell. Hot on 1 thread, Q4 + LUT is 15-50% slower than Q4
     (a 1-op kernel at 5.5-7 us).
   - Down at -21% is the cheapest possible win, but a slower kernel is a cost: the owner's call
     after the probe.
4. **Not worth it here:**
   - **Zero points** (-3 to -4% for +0.125 bpw).
   - **g64** (-6% / -11% for +0.125 bpw). Mixed precision buys more per bit.
   - **Rotation seed search / learned rotations.** Seeds spread +-0.5%. The literature agrees:
     weight-only gains are about nil once inputs are incoherent.
   - **Rank-8 corrections.** They can reach at most 11-17% of the error, in-sample, for ~0.19 bpw.
   - **Block LDLQ with whole-group trellis sequences.** It loses GPTQ's in-group feedback and
     ends up 2-6x worse.

## 1. Decode speed

`tools/xq_bench.c` checks every new kernel against a scalar reference, then times them.
Conditions: 9700X, loaded desktop, 3 runs of min-of-3. Each cell is the range in us per
matrix, cold 8-thread GB/s in brackets. Matrix shapes: gate_up 1024 x 2048 (3 bpw + f16
scales) and down 2048 x 512 for Q4.

| kernel | hot 1T | hot 8T | cold 1T | cold 8T |
|---|---|---|---|---|
| bp3 zen5 asm (today) | 11.5-14.5 | 11.8-14.1 | 28.5-33.3 | 118-121 (54-55) |
| bp3 C | 18.1-19.4 | 18.9-19.9 | 26.3-37.8 | 117-125 (53-56) |
| bp3 C + zero points | 18.4-19.9 | 19.0-20.2 | 27.3-38.2 | 115-128 (51-57) |
| bp3 + LUT (any 8 u8 levels) | 17.8-19.1 | 19.2-19.7 | 31.1-36.9 | 117-122 (54-56) |
| tcq8 (row sequences, 256 entries) | 18.6-22.9 | 21.0-23.2 | 42.3-53.6 | 102-122 (54-64) |
| tcq7 (row sequences, 128 entries) | 12.6-14.7 | 14.6-14.7 | 37.1-42.3 | 115-120 (55-57) |
| tcqs8 (step sequences, 256) | 18.4-23.0 | 20.6-23.4 | 32.4-38.9 | 116-121 (54-56) |
| **tcqs7 (step sequences, 128)** | **12.1-13.8** | **13.8-13.9** | **28.9-33.6** | **118-123 (53-55)** |
| q4 (today) | 5.5-7.2 | 6.1-6.2 | 19.8-22.9 | 79-81 (53-55) |
| q4 + LUT (any 16 u8 levels) | 6.3-8.4 | 6.4-7.3 | 15.4-18.2 | 78-80 (54-56) |

How the TCQ decode works (C intrinsics, not yet asm), per 64 weights (8 rows x 8 columns):
1. One load of the step's 24 bytes.
2. `vpermb` puts each row's previous byte and 3 bytes in a qword.
3. `vpmultishiftqb` cuts the eight 7-bit states.
4. `vpermi2b` looks them up in the 128-entry u8 codebook (L=8 adds a second `vpermi2b` and a
   blend).
5. The same `vpdpbusd`, scale and zero-point path as BP3.

That is 5 ops, against BP3's 6.

## 2. Quality on synthetic experts

`zig build bench-xq --release=fast` (`src/bench_xq.zig`), 4 experts at the real shapes, 256 fit
tokens and 512 held-out tokens.

The generator:
- Weights: Student-t(5) weights with log-normal row and column scales, outlier columns, and a
  rank-16 part.
- Inputs: log-normal channels, 0.5% of them x20 ("massive"), mixed through rank 8.
- down's inputs: silu(gate) * up of those.
- The reference is GPTQ today: Hadamard rotation, GPTQ, 128-groups, BP3 / Q4.

The metric is held-out relative output error `||(W-Q)X^T||^2 / ||WX^T||^2`. The table is for
mix 0.15, seed 1, with the mix 0.05, seed 2 run in brackets. The trellis uses scale factor
1.15: 1.0 gives -20%, 0.9 gives -9%, and 1.1-1.2 give -24 to -25%.

| variant | bpw | gate_up | down |
|---|---|---|---|
| imatrix RTN | as today | +280% (+166%) | +46% (+28%) |
| **GPTQ today** | 3.125 / 4.125 | 1.27e-2 (1.62e-2) | 6.82e-3 (7.64e-3) |
| GPTQ + LUT (Lloyd-Max levels) | same | -9.5% (-9.6%) | **-20.9% (-20.8%)** |
| GPTQ + f16 zero points | +0.125 | -4.2% (-4.3%) | -3.5% (-3.4%) |
| GPTQ g64 | +0.125 | -6.4% (-6.2%) | -11.8% (-11.3%) |
| **TCQ steps L=7 (tcqs7)** | 3.125 | **-24.4% (-24.1%)** | (3-bit: +170%) |
| TCQ steps L=8 | 3.125 | -26.5% (-26.1%) | (3-bit: +162%) |
| TCQ L=8, block LDLQ (row sequences) | 3.125 | +141% (+84%) | - |
| block LDLQ, RTN in group | 3.125 | +376% (+236%) | - |
| GPTQ +1 bit | +1 | -72% | -74% |
| GPTQ, seeds 2-4 | same | -0.4 to +0.1% | -0.2 to +0.5% |
| GPTQ, no rotation | same | +423% (+436%) | +157% (+158%) |

- On weight MSE alone (Gaussian groups of 128, same Viterbi and scale search; scratch code, not
  committed), the TCQ codebooks
  give uniform 3-bit 0.0353, Lloyd-Max 0.0318, TCQ L=7 0.0243, L=8 0.0229, L=10 0.0212.
  QTIP's L=12 figure is 0.0198 ([full](https://arxiv.org/html/2406.11235)).
- What carries over through GPTQ depends on keeping its feedback. That is why the trellis
  sequence runs over the 8 rows of one 8-column step, not along a row.
- **The generator decides a lot.**
  - Rotated, it makes GPTQ beat RTN by 3.8x (massive channels x20) or 1.2-1.3x (x4 or x1).
    Real layer 20 gained 1.7x, but unrotated (`22`).
  - Unrotated, the synthetic data goes the opposite way from the real model: GPTQ is *worse*
    than RTN (+423% vs +295% at x20, +336% vs +194% at x4). Its column scales are probably
    too uneven for 256 tokens and the prior. Treat it as a stress test, not a replica.
  - Across all four settings (input mix 0.15 / 0.05, massive x20 / x4 / x1), the candidates'
    ratios to GPTQ held:
    - tcqs7: -24.1% to -25.3%
    - LUT: -9.3% to -9.6% on gate_up, -20.8% to -21.0% on down
    - g64: -6%
    - zero points: -4%
  - The absolute GPTQ gain did not hold.
  - Rotation-seed spread and rank-8 share are near their i.i.d. limits by construction.
  - The probe below measures all of it on real weights.
- Rank-8 share of GPTQ's output error (in-sample upper bound): gate_up 11-17%, down 9-10%.
  A rank-8 factor pair costs ~0.19 bpw on gate_up. The same bits spent as +1 bit on the right
  matrices buy more. Errors of different experts are independent, so one correction shared
  across experts takes almost nothing.

## 3. Literature (2024-2026), ranked for this machine

Tags as in `24`: **full** = table read, **abs** = abstract, **snip** = secondary. "vs rot" means
the baseline already rotates, like ours. Most "big gains over GPTQ" in papers are against
unrotated GPTQ.

| technique | quality at ~3 bpw | CPU decode | quantize time | fits us |
|---|---|---|---|---|
| QTIP (bitshift TCQ, computed codes) | L2 W3 with fine-tuning, 7B/13B/70B: 5.28 / 4.69 / 3.26 vs QuIP# 5.41 / 4.78 / 3.35 vs AQLM 5.38 / 4.78 / 3.36. Gaussian 2-bit MSE: TCQ 0.069, E8P 0.089, Lloyd-Max 0.118 ([full](https://arxiv.org/html/2406.11235)) | GPU only. Our tcqs7 ties BP3 (above). | not reported; ours 6.8 s a gate_up, scalar | **Yes**: prototyped (tcqs7) |
| ik_llama IQ*_KT (integer trellis) | L3.1-8B IQ3_KT 8.143 vs Q3_K 8.149, IQ3_XXS 8.464 ([full](https://github.com/ikawrakow/ik_llama.cpp/pull/529)) | 7950X, IQ4_KT, L3.1-8B: 13.6 t/s TG, ~54 GB/s (derived), AVX2 only ([full](https://github.com/ikawrakow/ik_llama.cpp/pull/505)) | L3-8B 150-200 s on a 5975WX ([full](https://github.com/ikawrakow/ik_llama.cpp/pull/441)) | Proof that a CPU trellis can decode at DRAM speed |
| QuIP# (E8P 8-D lattice) | vs rot, 2-bit, no fine-tuning, L2 7B: scalar 11.2 vs E8P 8.22 ([full](https://arxiv.org/html/2402.04396)) | 16-bit codes in 8-D, a 1 KiB table | 70B: a few hours on 8 GPUs (same) | 2-bit tier only; dominated by TCQ |
| VPTQ / GPTVQ (vector + GPTQ) | VPTQ 3-bit L3-8B 6.97 vs QuIP 7.5 vs GPTQ 8.2 ([full](https://arxiv.org/html/2409.17066)). GPTVQ 2D 3.125b L2-7B 5.83 vs GPTQ 6.29, vs plain ([full](https://arxiv.org/html/2402.15319)) | GPTVQ 2D on a Snapdragon CPU: 26.2 t/s vs int4 23.8 (same) | VPTQ 7B 2 h on 4 A100; GPTVQ 7B 0.5-3 h on one H100 (same) | A 2-D 64-entry codebook fits `vpermi2w`. TCQ gains more for the same lookups. |
| HIGGS (Gaussian grids + linearity theorem) | L3.1-8B 3.25b: p=1 grids vs p=2-4 6.81-6.64; **KL-fitted per-layer allocation 6.39** ([full](https://arxiv.org/html/2411.17525v1)) | FLUTE, GPU | data-free grids; allocation needs 15 noise levels a layer | Its allocation idea is the cheapest lever after the format (below) |
| AQLM + PV-tuning | L2-7B 3.04b 5.46 | 1x16 codebook 1 MiB, not register-resident ([full](https://github.com/Vahe1994/AQLM)) | 7B ~1 GPU-day (same) | No |
| SpinQuant / FlatQuant / OSTQuant | FlatQuant W3A16: 7.52 vs QuIP 7.50 ([full](https://arxiv.org/html/2410.09426)) | same as ours | FlatQuant 7B 0.67 h, SpinQuant 25 min (same) | No: learned ≈ random rotation for weight-only (our seeds: +-0.5%) |
| MxMoE (per-linear ILP bits, on RHT+GPTQ) | vs rot, 3.25b: Qwen1.5-MoE 7.15 -> 7.02, Qwen2-MoE 6.11 -> 6.18 ([full](https://arxiv.org/html/2505.05799v1)) | - | not noted | Small; we already have per-layer allocation |
| MoEQuant (balanced calibration) | Task accuracy up, wiki ppl worse in every row ([full](https://arxiv.org/html/2505.03804v1)) | - | not reported | Judge by KL; `--balance` exists |
| GPTAQ (+ residual fix) | sym g128, no rotation, L2-7B: GPTQ 6.73 -> 6.53 -> 6.25 ([full](https://arxiv.org/html/2604.07955)) | free | ~GPTQ, +5% for the fix (same) | Have `--gptaq`; the residual fix is new |
| LQER / QERA (low-rank residual) | vs MXINT RTN only; no rotated-GPTQ baseline found ([full](https://arxiv.org/html/2410.06040v2)) | extra GEMV | SVD, minutes | No (section 2) |
| SqueezeLLM / SpQR (outliers) | vs plain only ([full](https://arxiv.org/html/2306.07629)) | sparse path | 7B 11 min k-means (same) | No: rotation does the job (no-rotation row above) |
| T-MAC / bitnet.cpp | uniform bitplanes only, no codebooks ([full](https://arxiv.org/html/2407.00088)) | ~3-5x over llama.cpp single-thread; bandwidth-bound multi-thread | - | Confirms: multi-thread is bandwidth-bound |

Not checked: QMoE, GEMQ, D²-MoE, Sub-MoE, ResMoE, k-quant super-block scales, Any-Precision.

## 4. What to build next (ranked)

1. **Real-model probe tonight** (commands below). It decides 2 and 3.
2. **tcqs7 for gate_up**, if the probe shows at least -15% held-out gate_up error on 3 layers.
   - The work:
     - a format kind `tcq3` in `xmat`/`xlayout` (same 384-byte tiles plus a 128-byte codebook
       per layer)
     - a zen5 asm or tuned C gemv
     - `gemm_bpx`
     - the GPU xcache kernel (a 128-entry table in shared memory)
     - quantizing through `gptq_grid.trellisSteps` in `quantLayer`
     - an entry in `xerr` and `alloc`
   - Compile time is measured: 6.7-6.9 s a gate_up on one thread with the scalar Viterbi with
     per-survivor feedback, so ~2.4 h for 10,240 experts on 8 threads. The Viterbi has to be
     vectorized first, with 128 states in 8 zmm and the 8-way min as a shuffle tree. 16x would
     bring it to ~10 min. Prototype `grid` GPTQ is also scalar (0.6-0.9 s a matrix vs 0.06 for
     `gptq.solve`).
3. **Q4 + LUT for down**, if the probe shows at least -15% on down.
   - Smaller: 16 u8 levels per layer in the header, one `vpshufb` in the Q4 kernels (C, gemm,
     GPU), and `gptq_grid.grid` in `quantLayer`.
   - The 8-level LUT on gate_up (-10%) is superseded by 2.
4. **Bit allocation by measured KL** (HIGGS-style per-layer error-to-KL coefficients) on top of
   the new formats, under the 15 GB budget. `alloc --sens` already exists. The new formats move
   every layer's error-per-bit curve, so re-run `zn compile --sens` after 2-3.
5. Skip: zero points, g64, seed search or learned rotations, low-rank residuals, outlier
   splitting, AQLM/VPTQ-size codebooks.

Rough expectation, not measured: suppose KL tracks the summed output error, and gate_up and
down each carry half of it. Then -24% / -21% takes 0.0675 to ~0.052. The rest of the way to
0.040 has to come from allocation (4), calibration, and GPTAQ.

## 5. Tonight's measurements (real model; nothing here writes an experts file)

```
zig build --release=fast
# 0. smoke run first: the --formats path has never run on a real-shaped model. If it fails,
#    stop and report; `zig build bench-xq --release=fast` (synthetic) is the fallback.
./zig-out/bin/zn quant --probe 20 --rotate --formats --model ~/.zinc/models/raw \
  --text src/cli/calib.txt --tokens 4096 --samples 2
# 1. real weights, held-out output error per expert: RTN -> GPTQ -> GPTQ + LUT -> tcqs7,
#    rotated as compile does. tcqs7 takes ~7 s a gate_up and ~4 s a down on one thread, so
#    ~1-2 min of quantizing a layer at 16 samples, plus the walk. Early, middle, late layers:
for L in 5 20 35; do
  ./zig-out/bin/zn quant --probe $L --rotate --formats --model ~/.zinc/models/raw \
    --text src/cli/calib.txt --tokens 16384 --samples 16 | tee ~/.zinc/probe-formats-$L.txt
done
# the trellis scale, if tcqs7 is close: ZINC_TCQ_SF=1.0 / 1.3 (default 1.15) on layer 20
ZINC_TCQ_SF=1.3 ./zig-out/bin/zn quant --probe 20 --rotate --formats --model ~/.zinc/models/raw \
  --text src/cli/calib.txt --tokens 16384 --samples 16

# decode bench on the idle machine (no model needed): 8 and 16 threads
clang -std=c23 -O3 -march=native -pthread tools/xq_bench.c src/cpu/gemv_bp3_zen5.S \
  src/cpu/gemv_bp3_avx512.c src/cpu/gemv_q4_avx512.c src/quant/quant_bp3.c src/quant/quant_q4.c \
  src/oracle/gemv_bp3_oracle.c src/oracle/gemv_q4_oracle.c -lm -o /tmp/xqb
/tmp/xqb 8 1536; /tmp/xqb 16 1536
# synthetic quality bench (no model): zig build bench-xq --release=fast
```

How to read the probe: the "all held out" line gives gate, up and down as arrows in this order:
RTN -> GPTQ -> GPTQ + LUT -> TCQ. For down, the TCQ column is 3-bit against a 4-bit baseline;
it is shown only for scale. Build 2 and 3 by the rules in section 4.

## 6. Real-model probe (2026-12-08)

`zn quant --probe L --rotate --formats --model /mnt/Secondary_Drive/qwen4_35b_a3b --text
qwen4_35b_a3b_work/gptq/calib.txt --tokens 16384 --samples 16 --threads 8` (the same text and
tokens as the GPTQ experts file; 12288 fit tokens, 4096 held out; 16 experts a layer). Held-out
relative output error, GPTQ today -> GPTQ + LUT -> tcqs7 (gate_up 3.125 bpw; down 4-bit):

| layer | gate | up | down 4-bit (GPTQ -> + LUT) |
|---|---|---|---|
| 5 | 6.769e-3 -> 6.097e-3 (-9.9%) -> **5.282e-3 (-22.0%)** | 9.384e-3 -> 8.471e-3 (-9.7%) -> **7.296e-3 (-22.3%)** | 6.246e-3 -> 4.935e-3 (-21.0%) |
| 20 | 1.137e-2 -> 1.028e-2 (-9.6%) -> **8.939e-3 (-21.4%)** | 1.449e-2 -> 1.311e-2 (-9.5%) -> **1.133e-2 (-21.8%)** | 7.287e-3 -> 5.719e-3 (-21.5%) |
| 35 | 9.208e-3 -> 8.310e-3 (-9.8%) -> **7.173e-3 (-22.1%)** | 1.399e-2 -> 1.258e-2 (-10.1%) -> **1.092e-2 (-21.9%)** | 6.951e-3 -> 5.470e-3 (-21.3%) |

On the fit tokens, gate_up GPTQ -> tcqs7: L5 2.643e-3 -> 2.029e-3, L20 5.003e-3 -> 3.859e-3,
L35 3.211e-3 -> 2.455e-3. The synthetic ratios (section 2) held on real weights: tcqs7 clears
the -15% bar of section 4 on all three layers, and LUT on down clears it too.

### Built from it (branch quant-tcq)

- `tcq3`, a format kind (`xmat.Kind.tcq3`, header code 0x83, file version 3 with the codebook
  in the header). `zn quant --gptq --bitplane --rotate --alloc tcq3,q4` writes it. `zn alloc`
  and `xerr` do not pick it: it is not in `Kind.all`.
- A full file is ~35 min at 16K calibration tokens, so `--layers A-B` (0-based, both ends
  included) builds it in chunks: the file is kept between runs and `FILE.progress` records the
  plan (the header's bytes) and the layers done, so a rerun resumes where it stopped (the walk
  still runs the layers before the chunk). Every chunk must use the same options: a resume
  refuses a file or a record made with another plan or rotation. The header is written only
  once the record lists every layer, so the loader refuses an unfinished file (its unwritten
  layers would read as zero experts). A chunk that is already done walks nothing. The walk must
  run on the same device in every chunk (the GPU trunk's walk differs slightly from the CPU's).
- Quantizing: `gptq_grid.quantTcq3` (trellisSteps on H). The L=7 step Viterbi runs on 16-wide
  vectors and matches the scalar one bit for bit.
- Kernels: the tcq3 C oracle, AVX-512 gemv and batched gemm, and the VRAM cache's `k_xc_mv`
  (codebook in shared memory). Every kernel is checked against the oracle in tests. Prefill's
  streamed experts (`xpf`) stay BP3/Q4 only, so tcq3 layers run there on the CPU.
