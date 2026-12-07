#!/usr/bin/env bash
# Software-only experiment; keep the accepted F250 co16_bw overlay loaded.
set -euo pipefail
cd "$(dirname "$0")/.."
unset LD_LIBRARY_PATH
CMAKE="${CMAKE:-/usr/bin/cmake}"
TOOLCHAIN="${SOC_TOOLCHAIN:-/home/projects/gerstl/ece382m/ultra96_toolchain.cmake}"
"$CMAKE" -S . -B build-attn-stage-kv \
    -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_SOC_GEMV=ON -DGGML_SOC_GEMV_FPGA=ON -DGGML_SOC_GEMV_XRT=ON \
    -DGGML_CPU_REPACK=OFF -DGGML_SOC_GEMM_WEIGHT_BITS=4 \
    -DGGML_SOC_GEMM_COMPUTE_ORDER=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
"$CMAKE" --build build-attn-stage-kv --target llama-cli -j"${SOC_BUILD_JOBS:-8}"
"$CMAKE" -S soc/tests/attn-profile -B build-attn-stage-kv/tests \
    -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" -DCMAKE_BUILD_TYPE=Release
"$CMAKE" --build build-attn-stage-kv/tests --target test-attn-profile -j"${SOC_BUILD_JOBS:-8}"
PKG="$(mktemp -d "$PWD/build-attn-stage-kv/package.XXXXXX")"
cp build-attn-stage-kv/bin/llama-cli "$PKG/llama-cli-attn-stage-kv"
cp soc/tools/run_attn_passes.py soc/tools/run_attn_stage_kv.py soc/tools/check_attn_stage_kv.py "$PKG/"
TEST="$(find build-attn-stage-kv/tests -type f -name test-attn-profile -print -quit)"
test -n "$TEST"
cp "$TEST" "$PKG/"
git rev-parse HEAD > "$PKG/BUILD_CHECKOUT_COMMIT.txt"
git diff --binary HEAD > "$PKG/BUILD_CHECKOUT_DIFF.patch"
(
    cd "$PKG"
    sha256sum llama-cli-attn-stage-kv test-attn-profile run_attn_passes.py \
        run_attn_stage_kv.py check_attn_stage_kv.py BUILD_CHECKOUT_COMMIT.txt \
        BUILD_CHECKOUT_DIFF.patch > SHA256SUMS
)
tar -czf "$PKG.tar.gz" -C "$PKG" .
echo "SOFTWARE PACKAGE: $PKG.tar.gz"
