#!/usr/bin/env bash
# Hardware-only experiment; the existing co16 ARM binaries remain compatible.
set -euo pipefail
cd "$(dirname "$0")/.."
unset SOC_GEMM_PS_CONFIG
export SOC_GEMM_BOARD_PART=avnet.com:ultra96v2:part0:1.2
export SOC_GEMM_BOARD_REPO="${SOC_GEMM_BOARD_REPO:-/misc/scratch/$USER/project/XilinxBoardStore/boards/Avnet}"
export SOC_GEMM_JOBS="${SOC_GEMM_JOBS:-8}"
test -d "$SOC_GEMM_BOARD_REPO" || { echo "Missing board repo $SOC_GEMM_BOARD_REPO"; exit 1; }
python3 -u soc/hw/gemm/sweep_q4.py --mhz 250 --lanes 16 --implement
