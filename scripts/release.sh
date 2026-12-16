#!/usr/bin/env bash
# Make the release tarball: zn + README/LICENSE + docs/23 (ZIR).
# Usage: scripts/release.sh [version]
set -euo pipefail
VER="${1:-dev}"
rm -rf "release-${VER}" "release-${VER}.tar.gz"
mkdir -p "release-${VER}"
zig build --release=fast -Dui=on
cp zig-out/bin/zn "release-${VER}/"
cp README.md LICENSE-APACHE LICENSE-MIT "release-${VER}/"
cp docs/23-zir-format.md "release-${VER}/"
tar czf "release-${VER}.tar.gz" "release-${VER}"
rm -rf "release-${VER}"
echo "built release-${VER}.tar.gz"
