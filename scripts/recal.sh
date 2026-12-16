#!/usr/bin/env bash
# Re-quantize the routed experts on the balanced calibration mix (calib/mix, see its MANIFEST.md)
# into a NEW file, gate old and new experts against the same references, print a per-set table.
# Real-model run: the main session starts it, in a quiet window (it loads the 35 GB model).
#   scripts/recal.sh [--dry-run]
# env: ZN (zig-out/bin/zn)  MODEL (~/.zinc/models/raw)  OLD (~/.zinc/models/experts.q4x)
#      OUT (~/.zinc/models/experts-mix.q4x)  REFS (/home/brook/data/zinc-scratch/gate-refs-new)
#      TOKENS (131072)  BALANCE (1)  MEMMAX (26G)  WORK (/home/brook/data/zinc-scratch/recal)
# Same flags as zn compile's quant step (--gptq --bitplane --rotate), only --text differs.
set -u
cd "$(dirname "$0")/.." || exit 4
ZN=${ZN:-zig-out/bin/zn}
MODEL=${MODEL:-$HOME/.zinc/models/raw}
OLD=${OLD:-$HOME/.zinc/models/experts.q4x}
OUT=${OUT:-$HOME/.zinc/models/experts-mix.q4x}
REFS=${REFS:-/home/brook/data/zinc-scratch/gate-refs-new}
TOKENS=${TOKENS:-131072}
BALANCE=${BALANCE:-1}
MEMMAX=${MEMMAX:-26G}
WORK=${WORK:-/home/brook/data/zinc-scratch/recal}
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1

# shares of --tokens: prose 3, chat 3, code 4, math 2, tools 2, multilingual 1
TEXT=(); for f in prose:3 chat:3 code:4 math:2 tools:2 multi:1; do TEXT+=(--text "calib/mix/${f%%:*}.txt:${f##*:}"); done

# never overwrite or alias an existing experts file (experts.q4x is a symlink to the current one)
OUT_REAL=$(realpath -m "$OUT")
if [ -e "$OUT" ] || [ -L "$OUT" ]; then echo "recal: $OUT exists; pick another OUT" >&2; exit 4; fi
for f in "$(dirname "$OUT_REAL")"/experts*.q4x; do
  [ -e "$f" ] && [ "$(realpath "$f")" = "$OUT_REAL" ] && { echo "recal: OUT aliases $f" >&2; exit 4; }
done
if [ $DRY = 0 ]; then
  for p in "$ZN" "$OLD" "$REFS"; do [ -e "$p" ] || { echo "recal: missing $p" >&2; exit 4; }; done
  [ -d "$MODEL" ] || { echo "recal: missing $MODEL" >&2; exit 4; }
fi

# the real-model scope (AGENT_RULES 5): 26 GB cap, no swap, first to be OOM-killed
run() { # run LOGFILE cmd...   (logs the command; gate exits 3 on a hard fail, which is not an error here)
  local log=$1; shift
  local cmd=(systemd-run --user --scope -q -p MemoryMax="$MEMMAX" -p MemorySwapMax=0 choom -n 1000 -- "$@")
  echo "+ ${cmd[*]}"
  [ $DRY = 1 ] && return 0
  "${cmd[@]}" 2>&1 | tee "$log"; return "${PIPESTATUS[0]}"
}

mkdir -p "$WORK"
echo "== 1. quantize on calib/mix ($TOKENS tokens, balance $BALANCE) -> $OUT"
run "$WORK/quant.log" "$ZN" quant --gptq --bitplane --rotate --stream "$WORK/stream" --model "$MODEL" --out "$OUT" --tokens "$TOKENS" --balance "$BALANCE" "${TEXT[@]}"
rc=$?; if [ $rc != 0 ]; then echo "recal: quant failed ($rc); log $WORK/quant.log" >&2; exit $rc; fi

echo "== 2. gate: old experts"
run "$WORK/old.log" "$ZN" gate --model "$MODEL" --experts "$OLD" --refs "$REFS" --json "$WORK/old.json"; rc=$?
[ $rc = 0 ] || [ $rc = 3 ] || { echo "recal: gate (old) failed ($rc)" >&2; exit $rc; }
echo "== 3. gate: new experts"
run "$WORK/new.log" "$ZN" gate --model "$MODEL" --experts "$OUT" --refs "$REFS" --json "$WORK/new.json"; rc=$?
[ $rc = 0 ] || [ $rc = 3 ] || { echo "recal: gate (new) failed ($rc)" >&2; exit $rc; }

echo "== per-set KL (nats), top-1, p99 KL vs the BF16 references"
if [ $DRY = 1 ]; then echo "(dry run: no table)"; exit 0; fi
python3 -I tools/calib/gate_table.py "old=$WORK/old.json" "new=$WORK/new.json"
