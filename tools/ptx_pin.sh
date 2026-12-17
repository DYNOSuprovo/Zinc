#!/bin/sh
# ptx_pin.sh FILE ISA ARCH...: set FILE's `.version` to ISA and prove ptxas assembles it for every ARCH
# (ptxas checks each instruction against the declared version; a compiler update cannot raise it silently).
set -e
f=$1 v=$2; shift 2
sed -i "s/^\.version .*/.version $v/" "$f"
[ "$(grep -c '^\.version ' "$f")" = 1 ] && grep -q "^\.version $v\$" "$f"
for a in "$@"; do "${PTXAS:-ptxas}" -arch="$a" "$f" -o /dev/null || { echo "ptx_pin: $f does not assemble for $a at .version $v" >&2; exit 1; }; done
