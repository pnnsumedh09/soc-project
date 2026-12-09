#!/usr/bin/env bash
# Isolated F250 GEMV-only + attention experiment. Run on Mario after sourcing Xilinx 2022.2.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
test "$(git branch --show-current)" = gemm-q4-f250-early-prefetch || {
  echo 'Run only from the gemm-q4-f250-early-prefetch worktree' >&2; exit 1;
}
ATTENTION_IP_SOURCE="${1:?Pass the exported, board-validated F250 attention IP directory}"
export SOC_GEMM_HW_EARLY_PREFETCH=1

# Keep the validated build and its overlay in its own worktree. This script
# writes only this branch's HLS/Vivado work directories and package.
bash soc/build_gemv_only_area.sh "$ATTENTION_IP_SOURCE" 2>&1 | tee early-prefetch-hardware.log

STEM=gemm_q4_f250_b64_o8_l16_sg_co16_bw_gemvonly_pf16_attn1
REPORT=soc/hw/vivado/$STEM
test -f "soc/hw/out/$STEM.bit"
test -f "$REPORT/timing_summary.rpt"
python3 - "$REPORT/timing_summary.rpt" <<'PY'
import re,sys
text=open(sys.argv[1]).read()
block=text.split('Design Timing Summary',1)[1]
row=re.search(r'^\s*([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+0\s+',block,re.M)
assert row and float(row.group(1)) >= 0 and float(row.group(2)) == 0, 'Routed 250 MHz timing failed'
print('Routed 250 MHz timing PASS: WNS',row.group(1),'TNS',row.group(2))
PY

unset LD_LIBRARY_PATH
CMAKE="${CMAKE:-/usr/bin/cmake}"
BUILD="$ROOT/build-early-prefetch"
"$CMAKE" -S . -B "$BUILD" \
  -DCMAKE_TOOLCHAIN_FILE="${SOC_TOOLCHAIN:-/home/projects/gerstl/ece382m/ultra96_toolchain.cmake}" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_SOC_GEMV=ON -DGGML_SOC_GEMV_FPGA=ON -DGGML_SOC_GEMV_XRT=ON \
  -DGGML_SOC_ATTENTION=ON -DGGML_SOC_GEMM_COMPUTE_ORDER=ON \
  -DGGML_SOC_GEMM_WEIGHT_BITS=4 -DGGML_CPU_REPACK=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
"$CMAKE" --build "$BUILD" --target llama-cli llama-server test-attention-board \
  -j"${SOC_BUILD_JOBS:-8}" 2>&1 | tee early-prefetch-software.log

PACKAGE=$(mktemp -d "$ROOT/early-prefetch-package.XXXXXX")
cp "soc/hw/out/$STEM.bit" "soc/hw/out/$STEM.hwh" "$PACKAGE/"
cp "$BUILD/bin/llama-cli" "$PACKAGE/llama-cli-attention"
cp "$BUILD/bin/llama-server" "$PACKAGE/llama-server-attention"
cp "$BUILD/bin/test-attention-board" "$PACKAGE/"
cp soc/tools/run_lfm2_columnwise.sh soc/tools/run_prefetch_ab.sh \
   soc/tools/run_prefetch_ab.py \
   soc/tools/summarize_decode_phases.py "$PACKAGE/"
cp "$REPORT/timing_summary.rpt" "$REPORT/utilization.rpt" "$PACKAGE/"
git rev-parse HEAD > "$PACKAGE/BUILD_CHECKOUT_COMMIT.txt"
git diff --binary HEAD > "$PACKAGE/BUILD_CHECKOUT_DIFF.patch"
(cd "$PACKAGE"; sha256sum * > SHA256SUMS)
tar -czf "$PACKAGE.tar.gz" -C "$PACKAGE" .
sha256sum "$PACKAGE.tar.gz" > "$PACKAGE.tar.gz.sha256"
echo "EARLY PREFETCH PACKAGE: $PACKAGE.tar.gz"
