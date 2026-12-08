#!/usr/bin/env bash
# One isolated experiment: native tests, both HLS IPs, combined route, ARM package.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v vitis_hls >/dev/null || { echo 'Load Xilinx 2022.2 first'; exit 1; }
command -v vivado >/dev/null
ROOT=$PWD
if [[ -n "${SOC_ATTENTION_RESUME_BUILD:-}" ]]; then
  BUILD=$(realpath "$SOC_ATTENTION_RESUME_BUILD")
  test -d "$BUILD/source/soc/hw/hls_work/attention/f250/solution/impl/ip" || {
    echo "Resume requires exported attention IP in $BUILD"; exit 1;
  }
  BASE=$(cat "$BUILD/BUILD_CHECKOUT_COMMIT.txt")
  git merge-base --is-ancestor "$BASE" HEAD || {
    echo "Resume checkout does not descend from $BASE"; exit 1;
  }
  while IFS= read -r path; do
    case "$path" in
      soc/ATTENTION_ENGINE.md|soc/build_attention_engine.sh|soc/hw/attention/tb.cpp|soc/hw/attention/check_export.py|soc/hw/gemm/build_hls.tcl|soc/hw/gemm/patch_f250_diag_rtl.py|soc/sw/hal2/soc_gemv_hal.c|soc/sw/hal2/soc_gemv_hal.h|soc/GEMV_COUNTERS.md|soc/GEMV_WEIGHT_BURST.md)
        cp "$ROOT/$path" "$BUILD/source/$path" ;;
      *) echo "Resume cannot reuse HLS after source change: $path"; exit 1 ;;
    esac
  done < <(git diff --name-only "$BASE" HEAD)
  git rev-parse HEAD > "$BUILD/BUILD_CHECKOUT_COMMIT.txt"
  git diff --binary HEAD > "$BUILD/BUILD_CHECKOUT_DIFF.patch"
  echo "ATTENTION RESUME: $BUILD"
else
  BUILD=$(mktemp -d "$PWD/attention-build.XXXXXX")
  # Snapshot tracked source and working-tree modifications; omit untracked build artifacts.
  git ls-files -z > "$BUILD/source-list"
  python3 - "$BUILD" <<'PY'
import sys, pathlib, shutil
b=pathlib.Path(sys.argv[1]); dest=b/'source';dest.mkdir()
for raw in (b/'source-list').read_bytes().split(b'\0'):
    if not raw: continue
    p=pathlib.Path(raw.decode())
    if p.is_file():
        q=dest/p;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
PY
  git rev-parse HEAD > "$BUILD/BUILD_CHECKOUT_COMMIT.txt"
  git diff --binary HEAD > "$BUILD/BUILD_CHECKOUT_DIFF.patch"
  echo "ATTENTION BUILD: $BUILD"
fi
cd "$BUILD/source"
export SOC_GEMM_WEIGHT_BITS=4 SOC_GEMM_HW_MHZ=250 SOC_GEMM_LANES=16
export SOC_GEMM_HW_BURST=64 SOC_GEMM_HW_OUTSTANDING=8 SOC_GEMM_HW_PART=xczu3eg-sbva484-1-i
export SOC_GEMM_WEIGHT_READ_BURST=256
export SOC_GEMM_BOARD_PART=avnet.com:ultra96v2:part0:1.2
export SOC_GEMM_BOARD_REPO="${SOC_GEMM_BOARD_REPO:-/misc/scratch/$USER/project/XilinxBoardStore/boards/Avnet}"
unset SOC_GEMM_PS_CONFIG
if [[ -z "${SOC_ATTENTION_RESUME_BUILD:-}" ]]; then
bash soc/tests/attention-engine/run_host.sh 2>&1 | tee "$BUILD/host-tests.log"
(
 unset LD_LIBRARY_PATH
 CMAKE=${CMAKE:-/usr/bin/cmake}
 "$CMAKE" -S soc/tests/attention-engine -B "$BUILD/native" -DCMAKE_BUILD_TYPE=Release
 "$CMAKE" --build "$BUILD/native" -j"${SOC_BUILD_JOBS:-8}"
 SOC_GEMV_BACKEND=emul SOC_GEMV_TRACE=0 SOC_GEMV_BANDWIDTH=0 SOC_GEMV_STATS=0 \
   "$BUILD/native/test-attention-integration"
) 2>&1 | tee "$BUILD/native-integration.log"
SOC_ATTENTION_HLS_STAGE=synth vitis_hls -f soc/hw/attention/build_hls.tcl 2>&1 | tee "$BUILD/attention-synth.log"
python3 soc/hw/attention/check_export.py soc/hw/hls_work/attention/f250/solution | tee "$BUILD/attention-synth-check.log"
SOC_ATTENTION_HLS_STAGE=export vitis_hls -f soc/hw/attention/build_hls.tcl 2>&1 | tee "$BUILD/attention-hls.log"
python3 soc/hw/attention/check_export.py soc/hw/hls_work/attention/f250/solution | tee "$BUILD/attention-check.log"
else
python3 soc/hw/attention/check_export.py soc/hw/hls_work/attention/f250/solution | tee "$BUILD/attention-check.log"
fi
if [[ "${SOC_GEMM_RESUME_EXPORT:-0}" == 1 ]]; then
  [[ -n "${SOC_ATTENTION_RESUME_BUILD:-}" ]] || { echo "GEMV export reuse requires an existing build"; exit 1; }
  test -f soc/hw/hls_work/gemm/q4_f250_b64_o8_l16_sg_co16_bw/solution/impl/export.zip || {
    echo "GEMV export missing; rerun HLS"; exit 1;
  }
  printf 'weight=%s scale=%s outstanding=%s\n' \
    "$SOC_GEMM_WEIGHT_READ_BURST" "$SOC_GEMM_HW_BURST" "$SOC_GEMM_HW_OUTSTANDING" |
    cmp -s - "$BUILD/gemm-export-settings.txt" || {
      echo "GEMV export settings differ; rerun HLS"; exit 1;
    }
  echo "GEMV EXPORT REUSED"
else
  SOC_GEMM_HW_STAGE=export vitis_hls -f soc/hw/gemm/build_hls.tcl 2>&1 | tee "$BUILD/gemm-hls.log"
  printf 'weight=%s scale=%s outstanding=%s\n' \
    "$SOC_GEMM_WEIGHT_READ_BURST" "$SOC_GEMM_HW_BURST" "$SOC_GEMM_HW_OUTSTANDING" \
    > "$BUILD/gemm-export-settings.txt"
fi
if [[ "${SOC_GEMM_DIAGNOSTIC:-0}" == 1 ]]; then
  python3 soc/hw/gemm/patch_f250_diag_rtl.py \
    soc/hw/hls_work/gemm/q4_f250_b64_o8_l16_sg_co16_bw/solution/impl/ip \
    2>&1 | tee "$BUILD/gemm-counter-patch.log"
fi
SOC_ATTENTION=1 SOC_GEMM_BUILD_STAGE=bitstream vivado -mode batch -source soc/hw/vivado/gemm/build_vivado.tcl 2>&1 | tee "$BUILD/route.log"
(
 unset LD_LIBRARY_PATH
 CMAKE=${CMAKE:-/usr/bin/cmake}
 "$CMAKE" -S . -B "$BUILD/arm" \
  -DCMAKE_TOOLCHAIN_FILE="${SOC_TOOLCHAIN:-/home/projects/gerstl/ece382m/ultra96_toolchain.cmake}" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_SOC_GEMV=ON -DGGML_SOC_GEMV_FPGA=ON -DGGML_SOC_GEMV_XRT=ON -DGGML_SOC_ATTENTION=ON \
  -DGGML_SOC_GEMM_COMPUTE_ORDER=ON -DGGML_SOC_GEMM_WEIGHT_BITS=4 -DGGML_CPU_REPACK=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
 "$CMAKE" --build "$BUILD/arm" --target llama-cli llama-server test-attention-board -j"${SOC_BUILD_JOBS:-8}"
) 2>&1 | tee "$BUILD/software.log"
PKG=$(mktemp -d "$BUILD/package.XXXXXX")
STEM=gemm_q4_f250_b64_o8_l16_sg_co16_bw_attn1
cp soc/hw/out/"$STEM".{bit,hwh} "$PKG/"
cp "$BUILD/arm/bin/llama-cli" "$PKG/llama-cli-attention"
cp "$BUILD/arm/bin/llama-server" "$PKG/llama-server-attention"
cp "$BUILD/arm/bin/test-attention-board" "$PKG/"
cp soc/tools/run_attention_engine.py soc/tools/run_attention_benchmark.sh soc/tools/run_attn_passes.py "$PKG/"
cp "$BUILD/BUILD_CHECKOUT_"* "$PKG/"
cp soc/hw/vivado/gemm_q4_f250_b64_o8_l16_sg_co16_bw_attn1/{timing_summary,utilization}.rpt "$PKG/"
cp "$BUILD/attention-check.log" "$PKG/"
printf 'weight_max_read_burst=%s\nscale_max_read_burst=%s\nread_outstanding=%s\n' \
  "$SOC_GEMM_WEIGHT_READ_BURST" "$SOC_GEMM_HW_BURST" "$SOC_GEMM_HW_OUTSTANDING" \
  > "$PKG/AXI_READ_SETTINGS.txt"
(cd "$PKG"; sha256sum * > SHA256SUMS)
tar -czf "$PKG.tar.gz" -C "$PKG" .
sha256sum "$PKG.tar.gz" > "$PKG.tar.gz.sha256"
echo "ATTENTION PACKAGE: $PKG.tar.gz"
