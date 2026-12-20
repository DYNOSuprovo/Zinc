#!/bin/bash
# 6/8-bit expert pipeline: error tables -> uniform q6 base -> xsens -> alloc -> GPTQ build -> KL.
# One stage a run:  ./quant468.sh errors|base|xsens|alloc|gptq|kl|all     (see quant468.md)
# Every stage is resumable (a finished stage is skipped), logged to $R/quant468-<stage>.log, not niced (NICE is empty, D14).
# Trunk: 8-bit by default (TRUNK_Q6=0); TRUNK_Q6=1 selects the 6-bit trunk.
set -u
ZN=${ZN:-/mnt/AI_Drive/ZInC/wt/q468/zig-out/bin/zn}
M=${M:-/mnt/AI_Drive/Models/ZInC/base-bf16}
R=/mnt/AI_Drive/ZInC/reports/kl-base
X=/mnt/AI_Drive/Models/ZInC/experts468
REF=${REF:-/mnt/AI_Drive/Models/ZInC/kl-ref-base-v2}        # top-k reference, KL stage only
SENSREF=${SENSREF:-/mnt/AI_Drive/Models/ZInC/sens-ref.logits} # FULL-logit reference, xsens only (970 MB, sens_text.txt, 1024 tokens)
TOKENS=${TOKENS:-16384}          # calibration tokens, as the old sweeps
BALANCE=${BALANCE:-}             # e.g. BALANCE=2 for the gptq stage (walk time x2); empty = off
BUDGETS=${BUDGETS:-"18"}   # GiB, alloc stage (Ava 2026-12-18: aim 18; raise if KL is bad, lower if KL is small)
PLAN_BUDGET=${PLAN_BUDGET:-18}   # which budget's plan the gptq stage builds
PLAN=${PLAN:-$R/quant468-plan-$PLAN_BUDGET.json}
XSENS_LAYERS=${XSENS_LAYERS:-}   # e.g. 0-9 to run a slice; empty = all 40
TRUNK_Q6=${TRUNK_Q6:-0}          # D15: 8-bit trunk (0). 1 = 6-bit trunk
BASE_KIND=${BASE_KIND:-q6,q6}    # xsens base (GU,DN): lowers q6->q4 (kld_xsens.zig:13-21)
ERRORS=$R/quant468-errors.json
SENS=$R/quant468-sens.json   # optional (xsens skipped at first, Ava 2026-12-18)
# Without SENS: one proxy sensitivity scaled by the measured KL of the bp3/q4 file (0.117, assistant tokens, ref v2).
BASE_KL=${BASE_KL:-0.117}
BASE=$X/exp_base_${BASE_KIND//,/-}.q4zb
OUT=${OUT:-$X/exp_468_b$PLAN_BUDGET.q4zb}
# Ava 2026-12-18: full burn by default (no nice, all threads) unless she says otherwise.
NICE=""
THREADS=${THREADS:-$(nproc)}

# Calibration texts: the public mix (calib-web/mix, tools/calib/mix_fetch.py + mix_build.py) only. No fallback.
# Never the KL reference sources (~/.zinc/evals/kl, kl-texts-tools) and never sens_text.txt.
if [ -z "${CALIB_TEXTS:-}" ]; then
  CALIB_TEXTS=$(ls /mnt/AI_Drive/Models/ZInC/calib-web/mix/*.txt 2>/dev/null | tr "\n" " ")
  [ -n "$CALIB_TEXTS" ] || { echo "no public calibration mix in /mnt/AI_Drive/Models/ZInC/calib-web/mix" >&2; exit 1; }
fi
TEXT_ARGS=()
for t in $CALIB_TEXTS; do
  case $t in */evals/kl/*|*/kl-texts-tools/*|*sens_text.txt) echo "refusing KL text as calibration: $t" >&2; exit 2;; esac
  TEXT_ARGS+=(--text "$t")
done

mkdir -p "$X"
cd "$R" || exit 1
exec 9>"$R/.quant468.lock"
flock -n 9 || { echo "another quant468.sh run holds the lock" >&2; exit 3; }

free_gib() { df -BG --output=avail /mnt/AI_Drive | tail -1 | tr -dc '0-9'; }
need() { # need GIB stage
  local f; f=$(free_gib)
  df -h /mnt/AI_Drive | tail -1
  if [ "$f" -lt "$1" ]; then echo "$2: refuse: $f GiB free, need about $1 GiB" >&2; return 1; fi
}
trunk_env() { if [ "$TRUNK_Q6" = 1 ]; then echo ZINC_TRUNK_Q6=1; else echo ZINC_TRUNK_Q6=0; fi; }
# Hyper-connections, GDN a/b gates and the HC mixer stay BF16 (D13, Ava 2026-12-18; gpu_prec.zig class names).
EXACT=${EXACT:-hyper,gdn_ab,mixer}
# every stage (errors/gptq walks too) runs with this trunk; before 2026-12-18 23:00 the walks silently used the 4-bit default
export ZINC_TRUNK_Q6=$TRUNK_Q6 ZINC_TRUNK_Q4=0 ZINC_GPU_EXACT=$EXACT
summary() { echo "[$1] $2"; }
# run STAGE CMD...: log with start/end time, returns the command's status
run() {
  local stage=$1; shift
  local log=$R/quant468-$stage.log
  { echo "== $stage start $(date '+%F %T')"; echo "== trunk: $(trunk_env)  ZN=$ZN  calib: $CALIB_TEXTS"; echo "== cmd: $*"; } >> "$log"
  "$@" >> "$log" 2>&1; local rc=$?
  echo "== $stage end $(date '+%F %T') rc=$rc" >> "$log"
  return $rc
}

stage_errors() {
  if [ -s "$ERRORS" ]; then summary errors "exists: $ERRORS"; return 0; fi
  need 2 errors || return 1
  # quant_gptq.zig:12 (usage), :163 --errors, :171 errs_only (no --out needed), :258-266 in-memory walk writes the table; q468 line numbers differ slightly
  # kinds measured include q6 and q8s (xerr.zig:18). The old table took 610 s for 16384 tokens.
  run errors $NICE "$ZN" quant --threads "$THREADS" --gptq --bitplane --rotate --model "$M" --tokens "$TOKENS" "${TEXT_ARGS[@]}" --errors "$ERRORS"
  local rc=$?
  summary errors "rc=$rc $(grep -o 'done in [0-9]*s' "$R/quant468-errors.log" | tail -1) -> $ERRORS"
  return $rc
}

stage_base() {
  if [ -f "$BASE.done" ] && [ -s "$BASE" ]; then summary base "exists: $BASE"; return 0; fi
  need 34 base || return 1   # est. ~23 GiB file + ~7 GiB stream checkpoint (estimate)
  # Base = uniform q6/q6 GPTQ: xsens lowers ONE step (q6 -> q4, kld_xsens.zig:13-21), and alloc fits s = dKL/(e_rtn(to)-e_gptq(base))
  # per layer (xalloc.zig:129-158) then prices any kind linearly. q6->q4 gives a large dKL right where the plan lives
  # (q4..q8s mix). A q8s base would measure q8s->q6, a tiny dKL (noise, skipped when <= 0).
  # quant_gptq.zig:10 usage, :110 --out, :159 --alloc "GU,DN" (load.zig:398 accepts q6|q8s), stream dir = OUT.gptq-stream (resumes; quant_gptq.zig stream_dir_arg orelse "{s}.gptq-stream").
  run base $NICE "$ZN" quant --threads "$THREADS" --gptq --bitplane --rotate --alloc "$BASE_KIND" --model "$M" --tokens "$TOKENS" "${TEXT_ARGS[@]}" --out "$BASE"
  local rc=$?
  [ $rc -eq 0 ] && touch "$BASE.done"
  summary base "rc=$rc $(ls -l "$BASE" 2>/dev/null | awk '{printf "%.2f GiB", $5/2^30}') $(grep -o 'done in [0-9]*s' "$R/quant468-base.log" | tail -1)"
  return $rc
}

stage_xsens() {
  if [ -f "$SENS.done" ] && [ -s "$SENS" ]; then summary xsens "exists: $SENS"; return 0; fi
  [ -f "$BASE.done" ] || { echo "xsens: run base first" >&2; return 1; }
  [ -s "$SENSREF" ] || { echo "xsens: full-logit reference missing: $SENSREF" >&2; return 1; }
  need 2 xsens || return 1
  # kld.zig:14 usage, :587-589 --xsens/--xsens-layers, :639 (needs BF16 experts, comparing), :739 -> kld_xsens.zig.
  # --ref is the FULL-logit reference (stage2.sh:7 made it: zn kld --text sens_text.txt --save ... --tokens 1024), NOT --ref-topk.
  # The journal is written after each run and the same command resumes it (kld_xsens.zig:5).
  local xl=(); [ -n "$XSENS_LAYERS" ] && xl=(--xsens-layers "$XSENS_LAYERS")
  run xsens env "$(trunk_env)" ZINC_GPU_EXACT="$EXACT" $NICE "$ZN" kld --threads "$THREADS" --model "$M" --experts "$BASE" --ref "$SENSREF" --xsens "$SENS" "${xl[@]}"
  local rc=$?
  if [ $rc -eq 0 ] && [ -z "$XSENS_LAYERS" ]; then touch "$SENS.done"; fi
  summary xsens "rc=$rc $(grep -c 'KL' "$R/quant468-xsens.log") KL lines -> $SENS"
  return $rc
}

stage_alloc() {
  [ -s "$ERRORS" ] || { echo "alloc: needs $ERRORS" >&2; return 1; }
  local sensarg=(--base-kl "$BASE_KL"); [ -s "$SENS" ] && sensarg=(--sens "$SENS")
  need 1 alloc || return 1
  # alloc.zig:9-10 usage, :40 --errors/--sens/--out/--budget-gib, :44-48 --gate-up/--down (kinds via bpx Kind.parse; explicit kinds clear cacheable_only).
  # Prints per-layer formats and "predicted KL" (alloc.zig:~140-160). q4/q4 is 15.5 GiB, so budgets below that cannot fit.
  local b rc=0
  for b in $BUDGETS; do
    run alloc "$ZN" alloc --errors "$ERRORS" "${sensarg[@]}" --budget-gib "$b" --gate-up bp2,bp3,q4,q6,q8s --down bp2,bp3,q4,q6,q8s --any-order --out "$R/quant468-plan-$b.json"
    local r=$?; [ $r -ne 0 ] && rc=$r
    summary alloc "budget $b GiB rc=$r: $(grep -h 'predicted KL' "$R/quant468-alloc.log" | tail -1)"
  done
  return $rc
}

stage_gptq() {
  if [ -f "$OUT.done" ] && [ -s "$OUT" ]; then summary gptq "exists: $OUT"; return 0; fi
  [ -s "$PLAN" ] || { echo "gptq: plan missing: $PLAN (run alloc)" >&2; return 1; }
  need $((PLAN_BUDGET + 12)) gptq || return 1   # file ~PLAN_BUDGET GiB + ~7 GiB stream checkpoint (estimate)
  # quant_gptq.zig:10 usage, :159 --alloc PLAN.json, :157 --balance, :165 --stream DIR (default OUT.gptq-stream; resumable).
  local bal=(); [ -n "$BALANCE" ] && bal=(--balance "$BALANCE")
  run gptq $NICE "$ZN" quant --threads "$THREADS" --gptq --bitplane --rotate --model "$M" --tokens "$TOKENS" "${TEXT_ARGS[@]}" "${bal[@]}" --alloc "$PLAN" --out "$OUT"
  local rc=$?
  [ $rc -eq 0 ] && touch "$OUT.done"
  summary gptq "rc=$rc $(ls -l "$OUT" 2>/dev/null | awk '{printf "%.2f GiB", $5/2^30}') $(grep -o 'done in [0-9]*s' "$R/quant468-gptq.log" | tail -1)"
  return $rc
}

stage_kl() {
  [ -f "$OUT.done" ] && [ -s "$OUT" ] || { echo "kl: build first: $OUT" >&2; return 1; }
  need 1 kl || return 1
  local tag; tag=$(basename "$OUT" .q4zb)
  local klog=$R/quant468-kl-$tag.log
  # kld.zig:15 usage (--experts, --ref-topk, --json), same env as sweep.sh:11 plus the 6-bit trunk (gpu.zig:1215 trunkQ6Usable).
  { echo "== kl start $(date '+%F %T')"; echo "== trunk: $(trunk_env) exact: $EXACT"; } >> "$R/quant468-kl.log"
  env ZINC_KLD_POS=1 "$(trunk_env)" ZINC_GPU_EXACT="$EXACT" $NICE "$ZN" kld --threads "$THREADS" --model "$M" --experts "$OUT" --ref-topk "$REF" --json "$R/quant468-kl-$tag.json" > "$klog" 2>&1
  local rc=$?
  { echo "== kl end $(date '+%F %T') rc=$rc log=$klog"; } >> "$R/quant468-kl.log"
  grep -E "^zn: .*(trunk|ZINC_TRUNK)" "$klog" | head -2 | tee -a "$R/quant468-kl.log"
  grep -E "^ +(chat|code|math|tools|wiki|all) " "$klog" | cut -c1-110 | tee -a "$R/quant468-kl.log"
  # masked.py: per-text and ALL assistant-only mean KL and p99 (needs the ZINC_KLD_POS dump)
  python3 -I "$R/masked.py" "$klog" 2>&1 | tee -a "$R/quant468-kl.log"
  summary kl "rc=$rc $(python3 -I "$R/masked.py" "$klog" 2>/dev/null | grep '^ALL')"
  return $rc
}

[ -x "$ZN" ] || { echo "zn not found: $ZN" >&2; exit 1; }
case ${1:-} in
  errors) stage_errors;; base) stage_base;; xsens) stage_xsens;; alloc) stage_alloc;; gptq) stage_gptq;; kl) stage_kl;;
  all) stage_errors && stage_base && stage_xsens && stage_alloc && stage_gptq && stage_kl;;
  *) echo "usage: $0 errors|base|xsens|alloc|gptq|kl|all" >&2; exit 1;;
esac
# BUILD ZN WITH `zig build --release=fast` (plain `zig build` = Debug, ~10x slower: cost 1.5 h on 2026-12-18).
