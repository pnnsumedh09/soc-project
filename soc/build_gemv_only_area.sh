#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v vitis_hls >/dev/null || { echo 'Load Xilinx 2022.2 first'; exit 1; }
command -v vivado >/dev/null || { echo 'Load Xilinx 2022.2 first'; exit 1; }

SOURCE_ATTENTION_IP="${1:?Pass the exported F250 attention IP directory from the working build}"
test -f "$SOURCE_ATTENTION_IP/component.xml"
ATTENTION_IP=soc/hw/hls_work/attention/f250/solution/impl/ip
mkdir -p "$(dirname "$ATTENTION_IP")"
cp -a "$SOURCE_ATTENTION_IP" "$(dirname "$ATTENTION_IP")/"

export SOC_GEMM_WEIGHT_BITS=4 SOC_GEMM_HW_MHZ=250 SOC_GEMM_LANES=16
export SOC_GEMM_HW_BURST=64 SOC_GEMM_HW_OUTSTANDING=8
export SOC_GEMM_HW_PART=xczu3eg-sbva484-1-i SOC_GEMM_HW_GEMV_ONLY=1
export SOC_GEMM_BOARD_PART=avnet.com:ultra96v2:part0:1.2
export SOC_GEMM_BOARD_REPO="${SOC_GEMM_BOARD_REPO:-/misc/scratch/$USER/project/XilinxBoardStore/boards/Avnet}"

SOC_GEMM_HW_STAGE=export vitis_hls -f soc/hw/gemm/build_hls.tcl
if [[ "${SOC_GEMM_HW_EARLY_PREFETCH:-0}" == 1 ]]; then
  python3 soc/hw/gemm/check_prefetch_export.py \
    soc/hw/hls_work/gemm/q4_f250_b64_o8_l16_sg_co16_bw_gemvonly_pf16/solution
fi
SOC_ATTENTION=1 SOC_GEMM_BUILD_STAGE=bitstream vivado -mode batch -source soc/hw/vivado/gemm/build_vivado.tcl

SUFFIX=
if [[ "${SOC_GEMM_HW_EARLY_PREFETCH:-0}" == 1 ]]; then SUFFIX=_pf16; fi
STEM=gemm_q4_f250_b64_o8_l16_sg_co16_bw_gemvonly${SUFFIX}_attn1
REPORT=soc/hw/vivado/q4_f250_b64_o8_l16_sg_co16_bw_gemvonly${SUFFIX}_attn1
if [[ ! -f "$REPORT/utilization.rpt" ]]; then
  REPORT=soc/hw/vivado/gemm_q4_f250_b64_o8_l16_sg_co16_bw_gemvonly${SUFFIX}_attn1
fi
echo "GEMV-ONLY HARDWARE: soc/hw/out/$STEM.{bit,hwh,xsa}"
echo "GEMV-ONLY REPORTS: $REPORT"
grep -A 12 'Design Timing Summary' "$REPORT/timing_summary.rpt"
grep -E '^\| (CLB LUTs|CLB Registers|Block RAM Tile|DSPs)[[:space:]]*\|' "$REPORT/utilization.rpt"
