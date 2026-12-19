#!/bin/bash
# Uniform GPTQ builds for in-memory mixing (2026-12-18 plan): gate_up q4 + down q6, then gate_up q6 + down q4.
# 8-bit trunk walk (D15), all 16 threads, resumable (OUT.gptq-stream). With experts468/exp_q8s-q8s_rtn.q4zb they cover q4/q6/q8s for both halves.
set -u
R=/mnt/AI_Drive/ZInC/reports/kl-base; M=/mnt/AI_Drive/Models/ZInC/base-bf16; X=/mnt/AI_Drive/Models/ZInC/experts468
ZN=/mnt/AI_Drive/ZInC/wt/q468cpu/zig-out-rel/bin/zn
export ZINC_TRUNK_Q6=0 ZINC_TRUNK_Q4=0 ZINC_GPU_EXACT=hyper,gdn_ab,mixer
T=(); for f in /mnt/AI_Drive/Models/ZInC/calib-web/mix/*.txt; do T+=(--text "$f"); done
for p in q4,q6 q6,q4; do
  o=$X/uni_${p/,/-}.q4zb
  [ -f "$o.done" ] && { echo "== $p exists"; continue; }
  echo "== $p start $(date +%T)"
  "$ZN" quant --threads $(nproc) --gptq --bitplane --rotate --model "$M" --tokens 16384 "${T[@]}" --alloc "$p" --out "$o" > "$R/uni_${p/,/-}.log" 2>&1; rc=$?
  echo "== $p rc=$rc $(date +%T) $(grep -o 'done in [0-9]*s.*' "$R/uni_${p/,/-}.log" | tail -1 | cut -c1-80)"
  [ $rc = 0 ] && touch "$o.done" || exit $rc
done
