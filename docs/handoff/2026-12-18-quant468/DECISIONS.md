# Quantization goal: decisions log (2026-12-18)

Goal: smallest weights read per token (excluding PLE), mean KL ≤ 0.03 overall and per text, p99 KL ≤ 0.50,
routers/norms/hyper-connections BF16, vision BF16 on CPU, MTP acceptance drop < 5%, serve decode ≥ ~160 tok/s.

## Facts the decisions rest on (measured today unless marked)

- Weights per part (base Qwen, counted from shard headers): routed experts 32.21 B, PLE 20.50 B, GDN attention 1.01 B,
  MTP head 0.86 B, lm_head 0.51 B, embedding 0.51 B, vision 0.45 B, norms + hyper-connections 0.34 B, QSA attention 0.29 B,
  shared experts 0.13 B, routers 0.02 B.
- **Read per token** (computed): active routed experts = 8/256 of 32.21 B = 1.01 B. Trunk read in full every token:
  GDN 1.01 + QSA 0.29 + lm_head 0.51 + shared 0.13 = 1.94 B, plus fixed BF16 parts (norms/HC 0.34 + routers 0.02).
  Embedding: 1 row a token (negligible). **So the trunk is about 2× the active experts in weights read per token.**
  The trunk's bits matter as much as, or more than, the experts' bits for the size goal.
- Weight error, round-to-nearest, Hadamard (reports/nvfp4/result.txt): int4 g128 0.117, int4 g128+zero 0.100,
  NVFP4 0.095 (4.5 bpw), int4 g32 0.097. NVFP4 ≈ int4 at equal bits.
- GPTQ held-out error, base Qwen (errors.log, layers 0-29 so far): tcq3 ≈ 0.78× bp3 on gate_up and down.

## D1. How to find the smallest expert bit mix that keeps KL ≤ 0.03

| Option | Pros | Cons |
|---|---|---|
| A. Uniform sweeps (bp3/q4, q4/q4, tcq3/q4, q4/q8), pick the smallest that passes | simple; every number is a real KL | coarse: one format for all 40 layers wastes bits on robust layers; 15 min per point |
| B. `zn kld --xsens` (real KL per layer, one format lower) + error table → `zn alloc` predicts any per-layer mix; build and verify the 1-2 best | per-layer, measured sensitivity; xsens runs on the quantized GPU path (fast); tools already built | xsens only measures "one format lower" from bp3/q4, so predictions for higher bits are extrapolated; needs a 1 MB/token full-logit BF16 reference |
| C. Quantize every layer once per format, splice layers, greedy search with real KL | exact KL for every mix; no GPTQ reruns | needs a new splice tool (hours); greedy over 80 groups is still many runs |

**Decision: B, with 2 points from A (bp3/q4 is needed anyway as the xsens base; q4/q4 as a calibration point above it).**
Re-check: A alone wastes bits; C costs hours of new code before any number. B uses built tools and real per-layer KL.
Fall back to C only if B's predictions miss the verified KL by more than about 30%.

## D2. How to measure the trunk's share of KL

| Option | Pros | Cons |
|---|---|---|
| A. Measure experts with a BF16 trunk, then trunk tiers (q4 / q6 / q8 / tiered) with the chosen experts | separates the two; additive approximation is fair at small KL | additivity is approximate |
| B. Only measure full recipes (trunk + experts together) | the true end number | cannot tell which part to change when it fails |
| C. Trunk with BF16 experts (CPU BF16, 0.2 s a token) | cleanest isolation | ~9 min a run on the CPU, and it is slow to iterate |

**Decision: A**, then confirm the final full recipe as in B. C only if A's sums disagree with B by more than about 30%.

## D3. Reference for KL

- Screening: 512 tokens a text, top-64 (`/mnt/AI_Drive/Models/ZInC/kl-ref-base-512`), 475 s to make.
- xsens needs a full-logit reference on one text: `sens_text.txt` (the last 1,800 chars of each of the 5 texts, so it
  does not overlap the screening reference), 1,024 tokens, ~1 GB.
- Final confirmation: 4,096 tokens a text (goal rule).

## D4. When to add Ada-specific kernels (dp4a / int8 & FP8 mma / cp.async)

Verified on sm_89 by compiling: cp.async yes; cp.async.bulk (TMA) no (sm_90); mma s4, s8, e4m3 yes; dp4a yes.
ZInC uses dp4a in 71 places, mma.sync once, cp.async never. tcq3 has no resident-expert GPU kernel (only k_xc_mv in
the VRAM cache; prefill runs tcq3 on the CPU, docs/30).

| Option | Pros | Cons |
|---|---|---|
| A. Kernel agent now | parallel | CPU builds slow the GPTQ runs; formats not chosen yet; multi-row gains blocked by the 3-row cap |
| B. After the formats are chosen, kernels for exactly those formats | no wasted work; targets the speed floor | 1-2 h later |
| C. Only what the speed floor needs | least work | may miss easy wins |

**Decision: B (includes C).** First likely kernel: resident tcq3 matvec. Tensor-core verify kernels after the 3-row cap fix.

## D5. The base mix scores 0.30, not ~0.07. Fault or real? (15:40)

Facts: cache off gives the same 0.3048 to 4 decimals, so the GPU expert cache is not the cause.
The old 0.0675 (docs/22) was one 511-token prose text. The old gate on these 5 kinds of text already gave
prose 0.222, tools 1.10 for bitplane 3/4 (docs/22). The chat/tools texts hold chat-template tokens the model was never
trained to predict (reference ppl 1156 on tools). So 0.30 is likely real, and the old 0.0675 is not comparable.

| Option | Pros | Cons |
|---|---|---|
| A. Measure the floor: BF16 experts vs the BF16 reference (same code path), PLE bf16 | says if 0.03 is reachable at all, and how much is eval noise | ~8 min (CPU BF16 experts) |
| B. Build q8/q8 experts and measure | near-lossless experts on the real quant path | ~15 min to build, 34 GB |
| C. Split KL by token type (template vs content) | shows where the KL sits | needs per-position output; may need code |

**Decision: A, plus the same mix with PLE bf16 (51 s) to remove PLE's share.** B only if A shows a large floor
(then B tells whether the floor is the CPU-vs-GPU path). C after, if template tokens dominate.
Result 15:33: PLE bf16 gives the same 0.3048 (ZINC_PLE_CODEC may only act in paired mode; unverified).
Option A is impossible: `zn kld` scores only with --experts or a package. Switched to option B: q8/q8 experts,
round-to-nearest (no GPTQ needed at 8 bits; weight error ~1e-5), BF16 trunk, cache off.

## D6. The tools text breaks the BF16 reference itself (15:50)

Per-position dump (8-bit experts): in tools, 174 of 511 positions have reference NLL > 10, on trivial JSON tokens
(`{"type": "object", "properties` -> `":` NLL 12.6). A working model predicts those near-certainly. So the BF16
forward is wrong on this text: an engine bug, not quantization. It also hurts real tool calling.

| Option | Pros | Cons |
|---|---|---|
| A. Locate it: tools-only perplexity on GPU batch 32, GPU batch 1, CPU only | finds which path is broken; ~15 min | the fix may take longer |
| B. Drop tools from the goal and continue | fastest | breaks the user's rule ("every single text"); hides a real bug |
| C. Replace the tools text | quick | same: hides the bug; changes the user's test set |

**Decision: A.** B and C change the user's rules, so they need her approval.
Result 16:00: NOT an engine bug. GPU batch 32, GPU batch 1 and CPU all give tools ppl 1121-1156, and the tokens match
the README's token IDs. The first 512 tools tokens are ALL system prompt (tool JSON): 0 assistant tokens.
The model is not trained to predict system/user text (high NLL on plain English there too: "You":12, "short":16 in chat's
user turn). KL on those positions measures noise in untrained predictions. Generation never samples there.
Assistant-only KL (masked.py on the position dump): q8/q8 experts ALL 0.0063 (chat 0.0041); bp3/q4 ALL 0.136.
Needs Ava's decision: score assistant tokens only, and give tools a window that has assistant turns?
Meanwhile: q4/q4 and q4/q8 GPTQ sweeps (both needed in every case).

## D7. Assistant-only scoring (Ava approved, 16:10)

| Option | Pros | Cons |
|---|---|---|
| A. Post-hoc mask from the position dump (masked.py), tools window 3072 tokens (~400 assistant tokens) | no engine change beyond the env-gated dump; works for every past run | tools reference costs ~10 min; tools window longer than the others |
| B. Masking inside zn kld | clean output | engine code + rebuild + tests |
| C. Trim tools to start near an assistant turn | short window | cuts the tool definitions the reply depends on: unrealistic |

**Decision: A.** Reference v2 = /mnt/AI_Drive/Models/ZInC/kl-ref-base-v2 (old 4 texts + tools 3072).
q4/q4 GPTQ (old ref, assistant-only): chat 0.045, code 0.096, maths 0.021, wiki 0.092 -> fails; 15.47 GiB.

## D8. Disk full at 16:20 (q4/q8 GPTQ failed at layer 26, NoSpaceLeft)

| Option | Pros | Cons |
|---|---|---|
| A. Delete the q8/q8 RTN file (32.7 GB) + diag logits | it rebuilds in 110 s; keeps all GPTQ per-layer checkpoints | floor rescore on reference v2 needs a rebuild |
| B. Delete the bp3/q4 and q4/q4 GPTQ checkpoint folders (29 GB) | the final files exist | they are the material for splicing per-layer mixes without GPTQ reruns |
| C. Delete base-bf16 or hub blobs | most space | base-bf16 is the reference model; hub blobs are not mine to judge |

**Decision: A.** The q4/q8 run resumes from its 26 saved layers after the tools reference.

## Results on reference v2, assistant tokens only (16:33)

| Experts (GPTQ+rotate) | size | chat | code | maths | tools | wiki | ALL mean | ALL p99 |
|---|---|---|---|---|---|---|---|---|
| bp3 / q4 | 12.97 GiB | 0.089 | 0.196 | 0.061 | 0.054 | 0.191 | 0.117 | 3.07 |
| q4 / q4 | 15.47 GiB | 0.045 | 0.096 | 0.021 | 0.056 | 0.092 | 0.062 | 1.37 |
| q8 / q8 RTN (old tools window) | 30.5 GiB | 0.004 | 0.005 | 0.008 | n/a | 0.007 | 0.006 | 0.11 |

Tools now has 606 assistant positions and behaves like the other texts. The p99 ≤ 0.50 rule is the harder one.

## Result: q4 / q8 GPTQ (20.47 GiB), v2 reference, assistant tokens only (16:50)
chat 0.025, code 0.054, maths 0.017, tools 0.040, wiki 0.059; ALL 0.0395, p99 0.80 -> FAILS.
Additive split (q8/q8 floor 0.006): gate_up at q4 costs ~0.022, down at q4 ~0.022. Both need more than 4 bits.

## External recipes (reports/gguf-recipes/, read from GGUF headers 16:55)
- Unsloth UD-Q4_K_XL: gate/up Q4_K (layers 0-23) then Q5_K; down Q5_K (0-15) then Q6_K; attention + shared + hyper Q8_0; lm_head Q6_K.
- Unsloth UD-Q5_K_XL: gate/up Q5_K 78% / Q6_K 22%; down Q6_K. UD-Q6_K_XL: all experts Q6_K.
- ISTA-DASLab GSQ-RCO (learned-grid quantizer + per-tensor bit allocation): experts 2-4.5 bpw mixed per tensor; task scores
  ~99.8% of BF16 at 3.5 bpw (Q3_K). No KL published.
- Both use 5- and 6-bit expert types. ZInC experts jump from 4 to 8 bits.

## D9. How to get the experts under ~0.02 (room for the trunk)

| Option | Pros | Cons |
|---|---|---|
| A. New q5 / q6 expert formats (group 32, asymmetric, like Q5_K/Q6_K), GPTQ, then per-layer alloc | the recipe every good quant uses; predicted ~0.01-0.02 at ~5-5.5 bpw | new quant code + AVX-512 + CUDA kernels + tests: hours |
| B. q8 in more layers / both projections with today's formats | no new code | ~24-30 GiB experts; more bytes a token -> likely under 160 tok/s |
| C. Better 4-bit quantizer (GSQ learned grid, or g32 asymmetric) | same size | ~15-30% less KL at best; not enough alone (need ~-60%) |

**Decision: A (with C's g32 asymmetric built into the new formats).** Multi-hour code work: needs Ava's approval (CLAUDE.md).

## Trunk results (q4/q8 experts fixed, assistant tokens only, 16:52)
| Trunk | VRAM | code | wiki | ALL | ALL p99 | trunk cost vs BF16 (0.0395) |
|---|---|---|---|---|---|---|
| BF16 | 4.31 GiB | 0.054 | 0.059 | 0.0395 | 0.80 | 0 |
| q8 (tiered) | 3.46 GiB | 0.054 | 0.061 | 0.0373 | 0.78 | ~0 |
| q6 | 1.71 GiB | 0.076 | 0.065 | 0.0461 | 1.08 | +0.007 |
| q4 (TODAY'S DEFAULT) | 1.34 GiB | 0.204 | 0.190 | 0.1230 | 2.07 | **+0.083** |
Today's default 4-bit trunk alone costs ~0.08 KL: far over the 0.03 limit by itself. Trunk must be q8 (or q6 with tiny experts' cost).

## D10. Disk for emulated q5-q7 files (each 30.5 GB + a 30.5 GB GPTQ checkpoint folder while it runs)
| Option | Pros | Cons |
|---|---|---|
| A. Delete bp3/q4 (file + checkpoints) and all finished checkpoint folders (keep q4/q4, q4/q8 files) | frees 63 GB; bp3 gate_up is out of the running at these KL levels | no per-layer splice from checkpoints (the .q4zb files still hold every layer) |
| B. Delete base-bf16 | 106 GB | it is the reference model |
| C. Pack q5-q7 for real first | small files | hours of kernel work before the first number |
**Decision: A**, and delete each new checkpoint folder once its file is complete.

## D11 (2026-12-18): trunk precision = 6-bit
- Options (measured with 4/8 experts, assistant tokens, ref v2): 8-bit 0.0373 (~0 added, 3.46 GiB VRAM); 6-bit 0.0461 (+0.007, 1.71 GiB); 4-bit 0.123 (+0.083, 1.34 GiB).
- 5-bit (est. +0.028) and 7-bit (est. +0.002): no trunk kernels exist; estimates from ~4x error per bit, unmeasured.
- Chosen by Ava: 6-bit, to keep VRAM for experts. Condition: if KL is an issue, revisit (8-bit, or test 7-bit).

## D12 (2026-12-18, Ava): first quant run settings
- xsens skipped at first (alloc uses --base-kl 0.117, the bp3/q4 assistant-token KL). Run xsens only if KL misses.
- Calibration: public mix only (calib-web/mix, 173K tokens). Tokens: 16K first, then 32K, then 64K... if unclear.
- Expert budget: 18 GiB first. Raise if KL is bad; lower if KL is small.
- All-8-bit (plain rounding) reference build first.
- Trunk hyper-connections, GDN a/b gates, mixer.up: keep at least 8-bit (long-context recall). BF16 under discussion (D13).

## D13 (2026-12-18, Ava): hyper-connections, GDN a/b gates, HC mixer = BF16
- 346M weights (counted from base-bf16 headers), read every token. Cost vs 8-bit: +0.35 GB read/token (~+0.5 ms, ~-7% at 160 tok/s, assuming 672 GB/s; unverified), +0.35 GB VRAM.
- Why: gpu_prec.zig records BF16 hyper+GDN cutting the int8 trunk KL ~0.027 -> ~0.0015 (old model, 2026-12-07); GDN gates set long-context memory decay.
- Run script: ZINC_GPU_EXACT=hyper,gdn_ab,mixer on every KL/xsens run. Engine default + package (zir build stores them int8 today) in wt/trunk6.
- Open: earlier trunk measurements may already have had these BF16 (tiered sets roomy_exact); not verified.

## D14 (2026-12-18, Ava): full burn by default
- Unless Ava says otherwise: run every job at full CPU and GPU, no nice/ionice, all 16 threads (`--threads $(nproc)`), taking priority over everything. Replaces the earlier low-priority default.
- Raising priority above normal (negative nice) needs sudo; Ava runs that herself if wanted.

## D15 (2026-12-18, Ava): trunk 8-bit (replaces D11 6-bit)
- 18 GiB experts (q4 gate_up / q6 down): KL assistant-only BF16 trunk 0.0383, 8-bit trunk 0.0393, 6-bit trunk 0.0521 (all with hyper,gdn_ab,mixer BF16 except the BF16-trunk run). 8-bit trunk costs ~0.001; experts are ~97% of the error.
- Note: errors/gptq walks of the 18 GiB build ran with the 4-bit trunk (quant468.sh never exported the trunk env). Fix before the next build.

## D16 (2026-12-18, Ava): after midnight, no single run longer than 15 min
- Anything longer must be pausable/resumable and run in slices of 15 min or less.
