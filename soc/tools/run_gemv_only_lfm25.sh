#!/usr/bin/env bash
set -euo pipefail
export SOC_BOARD_MODEL=/soc_final/gemm_board/models/LFM2.5-350M-QAD-Q4_0-output-q4.gguf
export SOC_BOARD_BIT=/soc_final/gemm_board/q4-f250-gemv-only-attention/gemm_q4_f250_b64_o8_l16_sg_co16_bw_gemvonly_attn1.bit
export SOC_BOARD_RESULTS_PREFIX=lfm25-gemvonly
exec "$(dirname "$0")/run_lfm2_columnwise.sh" "$@"
