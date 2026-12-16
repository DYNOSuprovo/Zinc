#!/bin/sh
# Night-runner emulation of the 16 GB box (docs/38): GTX 1080 8 GB (ZINC_PTX=61) + 16 GB
# RAM + NVMe, default 3.5-bit experts. A: the three tiers at --ram auto under a 15G cap.
# B: the speed target, same scope with all experts in RAM (MemoryMax=15G still holds the
# 12.97 GiB file beside trunk/KV only if it fits; if B refuses, that is the answer: the
# file does not fit and the tiers are the product). Real model: main session runs it.
set -u
zn=${ZN:-./zig-out/bin/zn}
export ZINC_ISA=avx2 ZINC_PTX=61
run() {
  echo "== $1"
  systemd-run --user --scope -q -p MemoryMax=15G -p MemorySwapMax=0 choom -n 1000 -- \
    /usr/bin/time -f "peak RSS %M KB, major faults %F" \
    env ZINC_ISA=avx2 ZINC_PTX=61 "$zn" bench model $2 --no-save 2>&1 \
    | grep -iE "RAM budget|experts tiered|expert cache|tok/s|decode|prefill|peak RSS|major faults|refused|error"
}
run "A tiers: --ram auto (GPU cache + RAM tier + prefetched SSD tail)" "--ram auto"
run "B target: all experts in RAM (no --ram)" ""
# also the explicit lite budget, for the doc's table
run "C --lite" "--lite"
