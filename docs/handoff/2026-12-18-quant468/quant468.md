# quant468: 6/8-bit expert pipeline

Script: `/mnt/AI_Drive/ZInC/reports/kl-base/quant468.sh`. Not yet run. Binary: `/mnt/AI_Drive/ZInC/wt/q468/zig-out/bin/zn` (override with `ZN=`).
Run one stage at a time: `./quant468.sh errors|base|xsens|alloc|gptq|kl|all`. Each stage is niced, resumable (finished stage skipped; `*.done` markers), single-instance (flock), and checks `df` first.
Logs: `reports/kl-base/quant468-<stage>.log` (start/end time, trunk setting, exact command). Big files: `/mnt/AI_Drive/Models/ZInC/experts468/`.
Trunk: every xsens and KL run sets `ZINC_TRUNK_Q6=1` (6-bit trunk). If KL is an issue, see if this can change: `TRUNK_Q6=0` runs the default trunk. Recorded in each log.

Variables: `CALIB_TEXTS` (default `/mnt/AI_Drive/Models/ZInC/calib-468/*.txt` if present, else `wt/klabl/src/cli/calib.txt`; KL texts are refused), `TOKENS` (16384), `BALANCE` (empty), `BUDGETS` ("16 18 20"), `PLAN_BUDGET` (18) or `PLAN`, `BASE_KIND` (q6,q6), `XSENS_LAYERS`, `REF`, `SENSREF`.

| Stage | What | Output | Time (est.) | Disk (est.) |
|---|---|---|---|---|
| errors | `zn quant --gptq --bitplane --rotate --errors` over q4/q6/q8s (and bp2/bp3/q8/tcq3) | `quant468-errors.json` | 10-15 min (old 4-format run: 610 s, 6 GB RSS) | ~0 |
| base | uniform q6/q6 GPTQ, the xsens base | `experts468/exp_base_q6-q6.q4zb` | 20-30 min (q4/q4 took 1099 s cold, q4/q8 535 s warm) | ~23 GiB file + ~7 GiB stream checkpoint; refuses under 34 GiB free |
| xsens | KL with each layer's gate_up / down lowered q6 to q4, 40 layers x 2 | `quant468-sens.json` | ~6-10 min (old bp3/q4 run: 5.7 min) | 1 GiB-ish, none new |
| alloc | plans for each budget, per-layer formats + predicted KL | `quant468-plan-<B>.json` | seconds | ~0 |
| gptq | GPTQ build of `PLAN` | `experts468/exp_468_b<B>.q4zb` | 20-40 min | ~B GiB + ~7 GiB; refuses under B+12 free |
| kl | KL vs `kl-ref-base-v2`, masked.py per-text + ALL assistant KL and p99 | `quant468-kl-<name>.{log,json}` | ~5-8 min | ~0 |

Disk now: 77 GiB free at writing. Base (23) + build (18) stay on disk together: about 50 GiB with checkpoints freed. Delete the base file after alloc if space is tight.
File sizes are estimates from bits per weight (q4 about 4.1 bpw measured from `exp_q4-q4`; q6 about 6.1 and q8s about 8.1 assumed). The `zn quant` start line prints the exact GiB.

## Why q6/q6 is the base
`kld_xsens.zig` lowers one step only (q8s to q6 to q4 to bp3 to bp2). `zn alloc` turns one measurement per layer and projection into a slope s = dKL / (e_rtn(to) - e_gptq(base)), then prices every kind linearly from the error table. A q6 base gives a large, clean dKL (q6 to q4) in the range the plan uses. A q8s base gives a tiny q8s to q6 dKL; entries with dKL <= 0 fall back to the median.

## Reference types
- xsens needs a full-logit reference: `--ref /mnt/AI_Drive/Models/ZInC/sens-ref.logits` (970 MB; `zn kld --text sens_text.txt --save ... --tokens 1024`, made by stage2.sh). `--ref-topk` is not accepted with `--xsens` (kld.zig:14).
- KL uses the top-k `kl-ref-base-v2`.

## Open points
- The existing sens-ref was made with the old binary; it is a BF16 reference and should still match, but its hash is checked only against the reference tokens.
- xsens under the Q6 trunk: the sens-ref is BF16-trunk logits, so base KL includes the trunk cost. The alloc offset absorbs it, but the slopes were validated only with a BF16 trunk (old runs). Set `TRUNK_Q6=0` for xsens if predictions miss.
- q6/q8s file kinds on CUDA and the new binary were read from the source in `wt/q468` (still in edit); nothing has been run. `shellcheck` is not installed; only `bash -n` was run.
- `zn alloc` default `down_above` rule (down at or above gate_up bits) applies; add `--any-order` by editing the script if wanted.

## Build mode (2026-12-18)
Always build the binary with `zig build --release=fast -p DIR`. Plain `zig build` gives a Debug binary (build.zig uses ReleaseFast only with --release); it ran every stage ~10x slower. Check: `nm DIR/bin/zn | grep -c integerOverflow` must print 0.
