#!/usr/bin/env bash
# CPU software experiment; keep the F250 co16_bw overlay loaded.
set -euo pipefail
cd "$(dirname "$0")/.."
unset LD_LIBRARY_PATH
CMAKE="${CMAKE:-/usr/bin/cmake}"
TOOLCHAIN="${SOC_TOOLCHAIN:-/home/projects/gerstl/ece382m/ultra96_toolchain.cmake}"
"$CMAKE" -S . -B build-register-kq \
    -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_SOC_GEMV=ON -DGGML_SOC_GEMV_FPGA=ON -DGGML_SOC_GEMV_XRT=ON \
    -DGGML_CPU_REPACK=OFF -DGGML_SOC_GEMM_WEIGHT_BITS=4 \
    -DGGML_SOC_GEMM_COMPUTE_ORDER=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
"$CMAKE" --build build-register-kq --target llama-cli llama-server -j"${SOC_BUILD_JOBS:-8}"
"$CMAKE" -S soc/tests/attn-profile -B build-register-kq/tests \
    -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" -DCMAKE_BUILD_TYPE=Release
"$CMAKE" --build build-register-kq/tests --target test-register-kq test-attn-profile -j"${SOC_BUILD_JOBS:-8}"
PKG="$(mktemp -d "$PWD/build-register-kq/package.XXXXXX")"
cp build-register-kq/bin/llama-cli "$PKG/llama-cli-register-kq"
cp build-register-kq/bin/llama-server "$PKG/llama-server-register-kq"
cp soc/tools/run_register_kq.sh soc/tools/run_register_kq.py soc/tools/check_register_kq.py "$PKG/"
for TEST in test-register-kq test-attn-profile; do
    FILE="$(find build-register-kq/tests -type f -name "$TEST" -print -quit)"
    test -n "$FILE"
    cp "$FILE" "$PKG/"
done
git rev-parse HEAD > "$PKG/BUILD_CHECKOUT_COMMIT.txt"
git diff --binary HEAD > "$PKG/BUILD_CHECKOUT_DIFF.patch"
(
    cd "$PKG"
    sha256sum llama-cli-register-kq llama-server-register-kq \
        test-register-kq test-attn-profile run_register_kq.sh run_register_kq.py check_register_kq.py \
        BUILD_CHECKOUT_COMMIT.txt BUILD_CHECKOUT_DIFF.patch > SHA256SUMS
)
tar -czf "$PKG.tar.gz" -C "$PKG" .
echo "SOFTWARE PACKAGE: $PKG.tar.gz"
