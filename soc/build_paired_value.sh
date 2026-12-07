#!/usr/bin/env bash
# ARM CPU-only microbenchmark. No FPGA bitstream or model load is required.
set -euo pipefail
cd "$(dirname "$0")/.."
unset LD_LIBRARY_PATH
CMAKE="${CMAKE:-/usr/bin/cmake}"
TOOLCHAIN="${SOC_TOOLCHAIN:-/home/projects/gerstl/ece382m/ultra96_toolchain.cmake}"
"$CMAKE" -S soc/tests/attn-profile -B build-paired-value \
    -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" -DCMAKE_BUILD_TYPE=Release
"$CMAKE" --build build-paired-value --target test-paired-value -j"${SOC_BUILD_JOBS:-8}"
PKG="$(mktemp -d "$PWD/build-paired-value/package.XXXXXX")"
TEST="$(find build-paired-value -type f -name test-paired-value -print -quit)"
test -n "$TEST"
cp "$TEST" "$PKG/"
git rev-parse HEAD > "$PKG/BUILD_CHECKOUT_COMMIT.txt"
git diff --binary HEAD > "$PKG/BUILD_CHECKOUT_DIFF.patch"
(
    cd "$PKG"
    sha256sum test-paired-value BUILD_CHECKOUT_COMMIT.txt BUILD_CHECKOUT_DIFF.patch > SHA256SUMS
)
tar -czf "$PKG.tar.gz" -C "$PKG" .
echo "CPU MICROBENCHMARK PACKAGE: $PKG.tar.gz"
