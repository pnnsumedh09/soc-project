#!/usr/bin/env bash
set -euo pipefail
export SOC_BOARD_MODEL=/soc_final/gemm_board/models/LFM2.5-1.2B-Instruct-Q4_0.gguf
export SOC_BOARD_BIT=/soc_final/gemm_board/q4-f250-lfm25-12b/gemm_q4_f250_b64_o8_l16_sg_co16_bw_gemvonly_attn1.bit
export SOC_BOARD_RESULTS_PREFIX=lfm25-12b
printf '%s  %s\n' de3f0f79a973a3ebbc1972aa04da785f8322de7b2055728c6888013dea99fd66 "$SOC_BOARD_MODEL" | sha256sum -c -
exec "$(dirname "$0")/run_lfm2_columnwise.sh" "$@"
