#!/usr/bin/env bash
# Software only; use the installed F250 co16 overlay.
set -euo pipefail
cd "$(dirname "$0")/.."
unset LD_LIBRARY_PATH
CMAKE="${CMAKE:-/usr/bin/cmake}"
TOOLCHAIN="${SOC_TOOLCHAIN:-/home/projects/gerstl/ece382m/ultra96_toolchain.cmake}"
"$CMAKE" -S . -B build-neon-kq \
    -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_SOC_GEMV=ON -DGGML_SOC_GEMV_FPGA=ON -DGGML_SOC_GEMV_XRT=ON \
    -DGGML_CPU_REPACK=OFF -DGGML_SOC_GEMM_WEIGHT_BITS=4 \
    -DGGML_SOC_GEMM_COMPUTE_ORDER=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
"$CMAKE" --build build-neon-kq --target llama-cli -j"${SOC_BUILD_JOBS:-8}"
"$CMAKE" -S soc/tests/attn-profile -B build-neon-kq/tests \
    -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" -DCMAKE_BUILD_TYPE=Release
"$CMAKE" --build build-neon-kq/tests --target test-neon-kq test-attn-profile -j"${SOC_BUILD_JOBS:-8}"
PKG="$(mktemp -d "$PWD/build-neon-kq/package.XXXXXX")"
cp build-neon-kq/bin/llama-cli "$PKG/llama-cli-neon-kq"
cp soc/tools/run_neon_kq.sh soc/tools/check_neon_kq.py "$PKG/"
for TEST in test-neon-kq test-attn-profile; do
    FILE="$(find build-neon-kq/tests -type f -name "$TEST" -print -quit)"
    test -n "$FILE"
    cp "$FILE" "$PKG/"
done
git rev-parse HEAD > "$PKG/BUILD_CHECKOUT_COMMIT.txt"
git diff --binary HEAD > "$PKG/BUILD_CHECKOUT_DIFF.patch"
(
    cd "$PKG"
    sha256sum llama-cli-neon-kq run_neon_kq.sh check_neon_kq.py test-neon-kq test-attn-profile \
        BUILD_CHECKOUT_COMMIT.txt BUILD_CHECKOUT_DIFF.patch > SHA256SUMS
)
tar -czf "$PKG.tar.gz" -C "$PKG" .
echo "SOFTWARE PACKAGE: $PKG.tar.gz"
