#!/usr/bin/env bash
# CPU software experiment; keep the F250 co16_bw overlay loaded.
set -euo pipefail
cd "$(dirname "$0")/.."
unset LD_LIBRARY_PATH
CMAKE="${CMAKE:-/usr/bin/cmake}"
TOOLCHAIN="${SOC_TOOLCHAIN:-/home/projects/gerstl/ece382m/ultra96_toolchain.cmake}"
"$CMAKE" -S . -B build-vector-exp \
    -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_SOC_GEMV=ON -DGGML_SOC_GEMV_FPGA=ON -DGGML_SOC_GEMV_XRT=ON \
    -DGGML_CPU_REPACK=OFF -DGGML_SOC_GEMM_WEIGHT_BITS=4 \
    -DGGML_SOC_GEMM_COMPUTE_ORDER=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
"$CMAKE" --build build-vector-exp --target llama-cli llama-server -j"${SOC_BUILD_JOBS:-8}"
"$CMAKE" -S soc/tests/attn-profile -B build-vector-exp/tests \
    -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" -DCMAKE_BUILD_TYPE=Release
"$CMAKE" --build build-vector-exp/tests --target test-vector-exp test-attn-profile -j"${SOC_BUILD_JOBS:-8}"
PKG="$(mktemp -d "$PWD/build-vector-exp/package.XXXXXX")"
cp build-vector-exp/bin/llama-cli "$PKG/llama-cli-vector-exp"
cp build-vector-exp/bin/llama-server "$PKG/llama-server-vector-exp"
cp soc/tools/run_vector_exp_benchmark.sh soc/tools/run_vector_exp.sh soc/tools/run_vector_exp.py soc/tools/check_vector_exp.py "$PKG/"
for TEST in test-vector-exp test-attn-profile; do
    FILE="$(find build-vector-exp/tests -type f -name "$TEST" -print -quit)"
    test -n "$FILE"
    cp "$FILE" "$PKG/"
done
git rev-parse HEAD > "$PKG/BUILD_CHECKOUT_COMMIT.txt"
git diff --binary HEAD > "$PKG/BUILD_CHECKOUT_DIFF.patch"
(
    cd "$PKG"
    sha256sum llama-cli-vector-exp llama-server-vector-exp \
        test-vector-exp test-attn-profile run_vector_exp_benchmark.sh run_vector_exp.sh run_vector_exp.py check_vector_exp.py \
        BUILD_CHECKOUT_COMMIT.txt BUILD_CHECKOUT_DIFF.patch > SHA256SUMS
)
tar -czf "$PKG.tar.gz" -C "$PKG" .
echo "SOFTWARE PACKAGE: $PKG.tar.gz"
