#!/usr/bin/env bash
# Software-only experiment; keep the accepted F250 co16_bw overlay loaded.
set -euo pipefail
cd "$(dirname "$0")/.."
unset LD_LIBRARY_PATH
CMAKE="${CMAKE:-/usr/bin/cmake}"
TOOLCHAIN="${SOC_TOOLCHAIN:-/home/projects/gerstl/ece382m/ultra96_toolchain.cmake}"
"$CMAKE" -S . -B build-attn-vpair \
    -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_SOC_GEMV=ON -DGGML_SOC_GEMV_FPGA=ON -DGGML_SOC_GEMV_XRT=ON \
    -DGGML_CPU_REPACK=OFF -DGGML_SOC_GEMM_WEIGHT_BITS=4 \
    -DGGML_SOC_GEMM_COMPUTE_ORDER=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
"$CMAKE" --build build-attn-vpair --target llama-cli llama-server -j"${SOC_BUILD_JOBS:-8}"
"$CMAKE" -S soc/tests/attn-profile -B build-attn-vpair/tests \
    -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" -DCMAKE_BUILD_TYPE=Release
"$CMAKE" --build build-attn-vpair/tests --target test-attn-profile test-paired-value -j"${SOC_BUILD_JOBS:-8}"
PKG="$(mktemp -d "$PWD/build-attn-vpair/package.XXXXXX")"
cp build-attn-vpair/bin/llama-cli "$PKG/llama-cli-attn-vpair"
cp build-attn-vpair/bin/llama-server "$PKG/llama-server-attn-vpair"
cp soc/tools/run_attn_passes.py soc/tools/run_attn_vpair.py soc/tools/check_attn_vpair.py \
    soc/tools/run_attn_vpair_benchmark.sh "$PKG/"
for NAME in test-attn-profile test-paired-value; do
    TEST="$(find build-attn-vpair/tests -type f -name "$NAME" -print -quit)"
    test -n "$TEST"
    cp "$TEST" "$PKG/"
done
git rev-parse HEAD > "$PKG/BUILD_CHECKOUT_COMMIT.txt"
git diff --binary HEAD > "$PKG/BUILD_CHECKOUT_DIFF.patch"
(
    cd "$PKG"
    sha256sum llama-cli-attn-vpair llama-server-attn-vpair test-attn-profile test-paired-value \
        run_attn_passes.py run_attn_vpair.py check_attn_vpair.py run_attn_vpair_benchmark.sh \
        BUILD_CHECKOUT_COMMIT.txt \
        BUILD_CHECKOUT_DIFF.patch > SHA256SUMS
)
tar -czf "$PKG.tar.gz" -C "$PKG" .
echo "SOFTWARE PACKAGE: $PKG.tar.gz"
