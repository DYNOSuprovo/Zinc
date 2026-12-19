#!/bin/bash
# Tools reference with assistant turns (3072-token window, ~400 assistant tokens), then rescore the built expert files.
ZN=/mnt/AI_Drive/ZInC/wt/klabl/zig-out/bin/zn; M=/mnt/AI_Drive/Models/ZInC/base-bf16; R=/mnt/AI_Drive/ZInC/reports/kl-base
V1=/mnt/AI_Drive/Models/ZInC/kl-ref-base-512; V2=/mnt/AI_Drive/Models/ZInC/kl-ref-base-v2; TD=/mnt/AI_Drive/Models/ZInC/kl-texts-tools
cd $R; while pgrep -f "sweep.sh" >/dev/null; do sleep 15; done
mkdir -p $TD $V2; cp /home/ava/.zinc/evals/kl/tools.txt $TD/tools.txt
date +%T; /usr/bin/time -f "tools ref: %e s" $ZN kld --model $M --texts $TD --save-topk /mnt/AI_Drive/Models/ZInC/kl-ref-tools-3072 --tokens 3072 --window 3072 --topk 64 > reftools.log 2>&1; echo "tools ref rc=$?"
for d in chat code math wiki; do ln -sf $V1/$d-000.topk $V2/$d-000.topk; done; ln -sf /mnt/AI_Drive/Models/ZInC/kl-ref-tools-3072/tools-000.topk $V2/tools-000.topk; ls -la $V2
for n in q8-q8_rtn bp3-q4 q4-q4 q4-q8; do f=/mnt/AI_Drive/Models/ZInC/experts/exp_$n.q4zb; [ -f $f ] || continue
  ZINC_KLD_POS=1 ZINC_XCACHE_MB=0 ZINC_TRUNK_Q4=0 ZINC_GPU_WEIGHTS=bf16 $ZN kld --model $M --experts $f --ref-topk $V2 > kldv2_$n.log 2>&1; echo "== $n rc=$?"; python3 -I $R/masked.py kldv2_$n.log; done; date +%T
