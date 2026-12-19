#!/bin/bash
# BUILD ZN WITH `zig build --release=fast` (plain `zig build` = Debug, ~10x slower: cost 1.5 h on 2026-12-18).
# All-8-bit (q8s/q8s) plain-rounding reference (D12). Build ~2 min, then KL twice:
#  (a) BF16 trunk, comparable with the old q8/q8 RTN (0.006);  (b) the chosen trunk: 6-bit + BF16 hyper/gdn_ab/mixer (D11, D13).
# Expert cache ON (GPU q8s kernel is bit-exact vs the CPU reference; the CPU path is the slow reference kernel).
set -u
R=/mnt/AI_Drive/ZInC/reports/kl-base; M=/mnt/AI_Drive/Models/ZInC/base-bf16; REF=/mnt/AI_Drive/Models/ZInC/kl-ref-base-v2
ZN=${ZN:-/mnt/AI_Drive/ZInC/wt/q468/zig-out/bin/zn}; O=/mnt/AI_Drive/Models/ZInC/experts468; F=$O/exp_q8s-q8s_rtn.q4zb
mkdir -p $O; date +%T
[ -s $F ] || { $ZN quant --threads $(nproc) --bitplane --rotate --alloc q8s,q8s --model $M --out $F > $R/quant_q8s.log 2>&1; echo "quant rc=$?"; tail -2 $R/quant_q8s.log; }
ZINC_KLD_POS=1 ZINC_TRUNK_Q4=0 ZINC_GPU_WEIGHTS=bf16 $ZN kld --threads $(nproc) --model $M --experts $F --ref-topk $REF --json $R/kl_q8s_bf16trunk.json > $R/kld_q8s_bf16trunk.log 2>&1; echo "kl bf16-trunk rc=$?"
python3 -I $R/masked.py $R/kld_q8s_bf16trunk.log | tail -8; date +%T
ZINC_KLD_POS=1 ZINC_TRUNK_Q6=1 ZINC_GPU_EXACT=hyper,gdn_ab,mixer $ZN kld --threads $(nproc) --model $M --experts $F --ref-topk $REF --json $R/kl_q8s_t6.json > $R/kld_q8s_t6.log 2>&1; echo "kl t6+exact rc=$?"
python3 -I $R/masked.py $R/kld_q8s_t6.log | tail -8; grep -h -i -m3 "trunk\|exact\|q6" $R/kld_q8s_t6.log; date +%T
