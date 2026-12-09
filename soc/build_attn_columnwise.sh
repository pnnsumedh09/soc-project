#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
BUILD=$(mktemp -d "$PWD/attn-columnwise-build.XXXXXX")

(
  unset LD_LIBRARY_PATH
  CMAKE=${CMAKE:-/usr/bin/cmake}
  "$CMAKE" -S soc/tests/attention-engine -B "$BUILD/native" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_SOC_GEMM_COMPUTE_ORDER=ON -DGGML_LLAMAFILE=OFF
  "$CMAKE" --build "$BUILD/native" --target test-attention-integration test-decode-only -j"${SOC_BUILD_JOBS:-8}"
  SOC_GEMV_BACKEND=emul SOC_GEMV_TRACE=0 SOC_GEMV_BANDWIDTH=0 SOC_GEMV_STATS=0 \
    "$BUILD/native/test-attention-integration"
  for mode in 0 1 2; do
    decode_only=$((mode != 0))
    columnwise=$((mode == 2))
    SOC_GEMV=1 SOC_GEMV_BACKEND=emul SOC_SWIGLU=1 SOC_GEMV_DECODE_ONLY="$decode_only" SOC_GEMV_COLUMNWISE="$columnwise" \
      SOC_GEMV_TRACE=0 SOC_GEMV_BANDWIDTH=0 SOC_GEMV_STATS=0 SOC_GEMV_VERIFY=0 \
      "$BUILD/native/test-decode-only"
  done
) 2>&1 | tee "$BUILD/native.log"

(
  unset LD_LIBRARY_PATH
  CMAKE=${CMAKE:-/usr/bin/cmake}
  "$CMAKE" -S . -B "$BUILD/arm" \
    -DCMAKE_TOOLCHAIN_FILE="${SOC_TOOLCHAIN:-/home/projects/gerstl/ece382m/ultra96_toolchain.cmake}" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_SOC_GEMV=ON -DGGML_SOC_GEMV_FPGA=ON -DGGML_SOC_GEMV_XRT=ON -DGGML_SOC_ATTENTION=ON \
    -DGGML_SOC_BOARD_DEFAULTS=ON \
    -DGGML_SOC_GEMM_COMPUTE_ORDER=ON -DGGML_SOC_GEMM_WEIGHT_BITS=4 -DGGML_CPU_REPACK=OFF -DGGML_LLAMAFILE=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
  "$CMAKE" --build "$BUILD/arm" --target llama-cli llama-server test-attention-board -j"${SOC_BUILD_JOBS:-8}"
) 2>&1 | tee "$BUILD/software.log"

PKG=$(mktemp -d "$BUILD/package.XXXXXX")
cp "$BUILD/arm/bin/llama-cli" "$PKG/llama-cli-attention"
cp "$BUILD/arm/bin/llama-server" "$PKG/llama-server-attention"
cp "$BUILD/arm/bin/test-attention-board" "$PKG/"
cp soc/tools/run_lfm2_columnwise.sh soc/tools/run_gemv_only_lfm25.sh "$PKG/"
git rev-parse HEAD > "$PKG/BUILD_CHECKOUT_COMMIT.txt"
git diff --binary HEAD > "$PKG/BUILD_CHECKOUT_DIFF.patch"
printf 'hardware_branch=gemm-q4-f250-attn-gemv-only-area\nhardware_commit=2a9163d5d\ngemv_only=1\nweight_max_read_burst=64\n' \
  > "$PKG/HARDWARE_BASELINE.txt"
(cd "$PKG"; sha256sum * > SHA256SUMS)
ARTIFACT="$PWD/gemv-only-attn-lfm25-software.tar.gz"
tar -czf "$ARTIFACT" -C "$PKG" .
sha256sum "$ARTIFACT" > "$ARTIFACT.sha256"
echo "SOFTWARE PACKAGE: $ARTIFACT"
