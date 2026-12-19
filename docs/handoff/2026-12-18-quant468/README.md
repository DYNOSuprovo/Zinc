# Handoff 2026-12-18: 4/6/8-bit experts, 8-bit trunk, in-memory mixing, speed

Branch: `wip/1219-handoff` (= `wip/1218-quant-up` + uipack path fix + `kld --experts-from`).
Model: base `Qwen/Qwen4-35B-A3B`, revision `c93e56b`, BF16. Hardware: RTX 4070 Ti SUPER 16 GB, Ryzen 7 7800X3D, 61 GB RAM.
Goal: a good quant first (mean assistant-only KL vs BF16 < 0.05, aim ≤ 0.03), speed second.

## 1. Results (all KL = assistant-only, 2,565 positions, `scripts/masked.py`)

### Expert budget sweep (8-bit trunk + BF16 hyper/GDN a/b/mixer, `ZINC_GPU_EXACT=hyper,gdn_ab,mixer`)

| Experts | Plan | KL | chat | code | math | tools | wiki |
|---|---|---|---|---|---|---|---|
| 16 GiB | `plans/sweep-plan-16.json` (gate_up q4; down q6 in 8 layers) | 0.0437 | 0.031 | 0.054 | 0.027 | 0.021 | 0.088 |
| 18 GiB | uniform gate_up q4 / down q6 (`plans/quant468-plan-18.json`) | **0.0378** | 0.031 | 0.060 | 0.028 | 0.010 | 0.064 |
| 20 GiB | `plans/sweep-plan-20.json` (gate_up q6 in 16 layers, down q6) | **0.0247** | 0.020 | 0.036 | 0.016 | 0.017 | 0.036 |
| 18 GiB per-expert | `plans/quant468-plan-18e.json` (`zn alloc --per-expert`) | **0.0291** (CPU-only run, `--gpu off`) | | | | | |

- Per-expert plans run CPU-only today: mixed-size experts are not VRAM-cacheable (`zn alloc --help`, "PARKED").
- Only 1,274 of 10,240 experts have a measured error in `plans/quant468-errors.json`; the rest use the layer average. More `--err-samples` / `--balance` would sharpen per-expert plans.
- A refit of alloc's gate_up/down weights from the 3 points (`plans/plan-fit-*.json`) was WORSE everywhere (16: 0.0462, 18: 0.0402, 20: 0.0307). Do not use it.
- Run-to-run noise on one text: about ±0.01; on the total: about ±0.003.

### Trunk (18 GiB experts)

| Trunk | KL | Note |
|---|---|---|
| BF16 (`ZINC_GPU_WEIGHTS=bf16`) | 0.0383 | |
| 8-bit + BF16 hyper/gdn_ab/mixer | 0.0393 (old calib) / 0.0378 | chosen (D15) |
| 8-bit, nothing BF16 | 0.0406 | +0.0028 for ~10% more speed |
| 6-bit + BF16 hyper/gdn_ab/mixer | 0.0521 | costs ~0.013 |
| 4-bit (`ZINC_TRUNK_Q4` default on old base) | 0.1180 | far too lossy |

8-bit experts reference (q8s/q8s): 0.0072 with BF16 trunk, 0.0223 with 6-bit trunk.

### Speed (`zn gen`, 400 tokens, story prompt, `results/speed/`)

| Setup | tok/s |
|---|---|
| old base, old all-4-bit experts, default 4-bit trunk | 138 |
| same, 8-bit trunk | 114 |
| same, 8-bit trunk + BF16 hyper/gdn_ab/mixer | 102 |
| 18 GiB q4/q6 experts, 8-bit trunk + BF16 parts | ~85 |
| + MTP | ~91-96 (1.7-2.1 tokens a round) |
| + DFlash2 | ~86-90 (2.0-2.1 tokens a round) |

- No kernel regression from the new formats: old and new binaries both give ~96 tok/s on the same old file.
- Decode is bandwidth-bound: the 8-bit trunk + BF16 parts read ~3.2 GiB/token vs ~1.3 GiB for the 4-bit trunk.
- Verify rounds cost ~2x a plain step (MoE: each row adds experts; fixed round overhead, see `2026-12-18-18-mtp-verify.md`: keep's second GDN pass + 993 KB logits download, unfused HC/norm kernels on the multi-row path).
- Your perf bundle `wip/1218-review` (`876da281`: TOKGAP, VFIX, PLACE_FIX, XEK_MV), NOT in main: on the old base with 8-bit trunk it takes MTP from ~98 to ~113 tok/s (+16%); 2-row rounds 15-19 ms → 10.6-14.2 ms. Plain decode unchanged.

## 2. What is in the code (`wip/1219-handoff`)

- `q6` (q4 lo + bp2 hi, 768 B/tile) and `q8s` (q4 lo + q4 hi, 1024 B/tile) expert formats: GPU kernels, AVX-512 VNNI CPU kernel (`src/cpu/gemv_split_avx512.c`, ~46x the reference), alloc + GPTQ support.
- Trunk: `default_exact = "hyper,gdn_ab,mixer"` (BF16). **Update 2026-12-19 (3e31b30b): the default is now `gdn_ab,mixer`; the hyper-connection matrices are int8 on the GPU. The commands and text below are historical.** NOTE: the merged default trunk is still 6-bit (`trunkQ6Usable`). Our runs set `ZINC_TRUNK_Q6=0 ZINC_TRUNK_Q4=0` for the 8-bit trunk (D15). Changing the default is open.
- `zn kld --experts-from A,B,C --alloc PLAN|GU,DN`: builds the experts in memory from uniform files, per layer or per expert, no file written. Checked exact: byte-identical KL JSON to the direct file.
- `ZINC_KLD_POS=1` on `zn kld` prints per-position `kpos` lines for `masked.py`.
- `ZINC_XERR_NO_TCQ3=1`: the errors stage skips tcq3 (88% of its time).
- `tools/uipack.zig`: the dep file escapes spaces in the build path.

## 3. Reproduce without re-quantizing

Files (NOT in git, NOT uploaded: rebuild them, ~20 min each for the two GPTQ files on a 7800X3D, see `scripts/uni.sh`): `uni_q4-q6.q4zb` (18 GiB, gate_up q4/down q6), `uni_q6-q4.q4zb` (21 GiB, gate_up q6/down q4), `exp_q8s-q8s_rtn.q4zb` (31 GiB, q8s plain rounding). With these three, any per-layer or per-expert plan over q4/q6/q8s is exact by mixing (GPTQ solves gate_up and down independently; `--gptaq` was off).

```
zig build --release=fast -p zig-out-rel        # plain `zig build` is Debug, ~10x slower
nm zig-out-rel/bin/zn | grep -c integerOverflow   # must print 0
export ZINC_TRUNK_Q6=0 ZINC_TRUNK_Q4=0 ZINC_GPU_EXACT=hyper,gdn_ab,mixer ZINC_KLD_POS=1
X=PATH_TO_EXPERT_FILES; H=docs/handoff/2026-12-18-quant468
zig-out-rel/bin/zn kld --threads 16 --model BASE_BF16_DIR --ref-topk $H/kl-ref \
  --experts-from $X/uni_q4-q6.q4zb,$X/uni_q6-q4.q4zb,$X/exp_q8s-q8s_rtn.q4zb \
  --alloc $H/plans/sweep-plan-20.json --json out.json > out.log 2>&1
python3 $H/scripts/masked.py out.log      # last line: assistant-only mean
```
About 2.5 min per plan on a 4070 Ti SUPER with nothing else running.
New plans: `zn alloc --errors $H/plans/quant468-errors.json --base-kl 0.117 --budget-gib B --gate-up q4,q6,q8s --down q4,q6,q8s --any-order [--per-expert] --out PLAN.json` (under a second).

To rebuild the uniform files (~20 min each on a 7800X3D; untimed on other CPUs, `scripts/uni.sh`): `zn quant --threads 16 --gptq --bitplane --rotate --model BASE --tokens 16384 --text $H/calib-mix/*.txt (each as --text) --alloc q4,q6 --out uni_q4-q6.q4zb`, same with `q6,q4`. The walk must run with the 8-bit trunk env above. The 8-bit file: the same command with `--alloc q8s,q8s --out exp_q8s-q8s.q4zb` (GPTQ instead of our plain rounding; at 8 bits the two differ by ~4e-5 relative error, so KL results should match within noise, unverified).

Folder contents: `kl-ref/` (top-64 reference of the BF16 model over `kl-texts/`; tools at 3,072 tokens, the rest 512), `kl-texts/` (from `zn eval fetch`), `calib-mix/` (public calibration mix, licences in `MANIFEST.md`/`manifest.tsv`), `plans/`, `scripts/` (absolute paths are Ava's; edit the variables at the top), `results/` (masked summaries and speed logs), `DECISIONS.md` (D11-D16).

## 4. Open, in priority order

1. Merge the perf bundle (`wip/1218-review`) into this branch and make it default; then the next verify costs (keep: argmax only instead of a full logits row; fused HC/norms on the multi-row path).
2. Regression: GPU test "q6q: a mixed trunk gives each class its bits in the plan and the upload" fails on this branch (expected 3264, found 0), passes on upstream 910da3cb. Cause not found.
3. Q6NeedsAct8 (`gpu.zig:2375,2706`): the 6-bit trunk falls back to the CPU in `zn gen` (act8 off). Not hit with the 8-bit trunk.
4. Decide the default trunk (8-bit per D15) and whether BF16 hyper/gdn_ab/mixer stays (+0.0028 KL for -10% speed).
5. Pick a budget: 20 GiB per-layer (0.025, runs on GPU) vs 18 GiB per-expert (0.029, needs a mixed-size GPU expert cache).
6. Unit tier on this branch was not rerun cleanly after the merge (1945 pass / 17 skip / 1 fail before; the fail, tools.diagnose_test absolute include, also fails upstream).
7. GPTQ walk is partly serial (~43% of build time at low CPU use); walking layer N+1 while solving layer N would cut builds from ~19 to ~12 min.
8. DFly2: not worth porting yet (shisuiki's own table: AL 3.67 vs MTP-1207 3.80); `dfly2/accept.py` fixed to match AngelSpec but not run (its TARGET path must point at the BF16 model). Assessments in `dfly2/`.
