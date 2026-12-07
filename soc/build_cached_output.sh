#!/usr/bin/env bash
# Software only. The installed F250 co16_bw overlay is compatible.
set -euo pipefail
cd "$(dirname "$0")/.."
unset LD_LIBRARY_PATH
CMAKE="${CMAKE:-/usr/bin/cmake}"
"$CMAKE" -S . -B build-cached-output \
    -DCMAKE_TOOLCHAIN_FILE="${SOC_TOOLCHAIN:-/home/projects/gerstl/ece382m/ultra96_toolchain.cmake}" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_SOC_GEMV=ON -DGGML_SOC_GEMV_FPGA=ON -DGGML_SOC_GEMV_XRT=ON \
    -DGGML_CPU_REPACK=OFF -DGGML_SOC_GEMM_WEIGHT_BITS=4 \
    -DGGML_SOC_GEMM_COMPUTE_ORDER=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
"$CMAKE" --build build-cached-output --target llama-cli -j"${SOC_BUILD_JOBS:-8}"
PKG="$(mktemp -d "$PWD/build-cached-output/package.XXXXXX")"
cp build-cached-output/bin/llama-cli "$PKG/llama-cli-cached-output"
cp soc/tools/run_cached_output.sh soc/tools/summarize_decode_phases.py soc/tools/summarize_cached_output.py "$PKG/"
git rev-parse HEAD > "$PKG/BUILD_CHECKOUT_COMMIT.txt"
git diff --binary HEAD > "$PKG/BUILD_CHECKOUT_DIFF.patch"
(
    cd "$PKG"
    sha256sum llama-cli-cached-output run_cached_output.sh summarize_decode_phases.py summarize_cached_output.py \
        BUILD_CHECKOUT_COMMIT.txt BUILD_CHECKOUT_DIFF.patch > SHA256SUMS
)
tar -czf "$PKG.tar.gz" -C "$PKG" .
echo "SOFTWARE PACKAGE: $PKG.tar.gz"
