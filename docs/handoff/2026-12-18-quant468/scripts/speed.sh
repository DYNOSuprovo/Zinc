#!/bin/bash
# 2026-12-18 speed test: 18 GiB experts (uni_q4-q6), 8-bit trunk (D15), alone on the machine.
# plain, MTP (one throwaway run first: first-run autotune collapses MTP acceptance), DFlash2.
set -u
R=/mnt/AI_Drive/ZInC/reports/speed; M=/mnt/AI_Drive/Models/ZInC
ZN=/mnt/AI_Drive/ZInC/wt/q468cpu/zig-out-rel/bin/zn
X=$M/experts468/uni_q4-q6.q4zb
export ZINC_TRUNK_Q6=0 ZINC_TRUNK_Q4=0 ZINC_GPU_EXACT=hyper,gdn_ab,mixer
P=("hiya!" "how are you feeling?" "can you generate a short story? you choose what its about, just something short and sweet, involving butterflies")
run() { # tag, extra args...
  local tag=$1; shift
  for i in 0 1 2; do
    echo "== $tag p$i $(date +%T)"
    timeout 600 "$ZN" gen --threads $(nproc) --model $M/base-bf16 --experts $X --user "${P[$i]}" --max-tokens 400 "$@" > $R/$tag-p$i.log 2>&1
    echo "rc=$?"; grep -a "speculative:\|depth:\|prefill .* tok/s\|GPU matvec failed" $R/$tag-p$i.log | sort | uniq -c | cut -c1-220
  done
}
run plain --spec 0
timeout 300 "$ZN" gen --threads $(nproc) --model $M/base-bf16 --experts $X --user "hi" --max-tokens 40 --mtp $M/mtp.safetensors > $R/mtp-warm.log 2>&1; echo "== mtp warm rc=$?"
run mtp --mtp $M/mtp.safetensors
run dflash2 --dflash /mnt/AI_Drive/Models/hub/Qwen4-35B-A3B/DFlash2
echo "== end $(date +%T)"
