#!/usr/bin/env bash
# Board: FPGA decode GEMV and attention, CPU prefill GEMM, full public benchmark.
set -euo pipefail
DEST=$(cd "$(dirname "$0")" && pwd)
MODEL=${1:-/soc_final/gemm_board/models/LFM2.5-350M-QAD-Q4_0-output-q4.gguf}
BIT=/soc_final/gemm_board/q4-f250-attention-engine.BY7btk/gemm_q4_f250_b64_o8_l16_sg_co16_bw_attn1.bit
MODEL_SHA=7072a8b7dcd0f8b7e5cc36f501971766c426cf2b774f370a357abfa523a2544d

test "$(id -u)" -eq 0 || { echo 'Run as root'; exit 1; }
test -f "$MODEL"
test -f "$BIT"
test "$(sha256sum "$MODEL" | cut -d ' ' -f 1)" = "$MODEL_SHA" || {
  echo 'LFM2.5 model SHA256 mismatch'; exit 1;
}
(cd "$DEST"; sha256sum -c SHA256SUMS)
if pgrep -af '[l]lama-server|[l]lama-cli'; then
  echo 'Stop the listed llama processes before loading the overlay'; exit 1
fi
if [[ -f /etc/profile.d/xrt_setup.sh ]]; then source /etc/profile.d/xrt_setup.sh; fi
python3 - "$BIT" <<'PY'
import sys
from pathlib import Path
from pynq import Overlay, PL, Clocks
bit = sys.argv[1]
cpu_khz = int(Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq').read_text())
assert 299000 <= cpu_khz <= 301000, cpu_khz
overlay = Overlay(bit, download=True)
assert overlay.is_loaded() and 249 < Clocks.fclk0_mhz < 251
assert int(overlay.ip_dict['attention_0']['phys_addr']) == 0xa0010000
assert Path('/sys/class/fpga_manager/fpga0/state').read_text().strip() == 'operating'
print('Overlay:', PL.bitfile_name, 'PL MHz:', Clocks.fclk0_mhz, 'CPU kHz:', cpu_khz)
PY

RESULTS=$(mktemp -d "$DEST/lfm25-attention-decode-only.XXXXXX")
echo "Results: $RESULTS"
COMMON_ENV=(
  -u SOC_DECODE_PROFILE_PATH -u SOC_LLM_PROFILE_PATH -u SOC_ATTN_PROFILE_PATH -u SOC_ATTN_PASS_PATH
  SOC_GEMV=1 SOC_GEMV_DECODE_ONLY=1 SOC_GEMV_BACKEND=fpga SOC_GEMV_STRICT=1 SOC_SWIGLU=1
  SOC_GEMV_OUTPUT_CACHEABLE=1 SOC_GEMV_VERIFY=0
  SOC_GEMV_TRACE=0 SOC_GEMV_PROFILE=0 SOC_GEMV_BANDWIDTH=0 SOC_GEMV_STATS=1
  SOC_ATTN_FPGA=1 SOC_ATTN_NEON_KQ=1 SOC_ATTN_NEON_VALUE=0
  SOC_ATTN_REGISTER_VALUE=1 SOC_ATTN_REGISTER_KQ=1 SOC_ATTN_STAGE_KV=1
  SOC_ATTN_PAIR_VALUE=1 SOC_ATTN_VECTOR_EXP=0 SOC_ATTN_PROFILE=0 SOC_ATTN_PASS_PROFILE=0
  SOC_LLM_PROFILE=0 SOC_LLM_PROFILE_NODES=0
)
printf '%s\n' "${COMMON_ENV[@]}" > "$RESULTS/settings.txt"

echo 'Running FPGA attention numerical and KV-cache checks...'
taskset -c 0 env "${COMMON_ENV[@]}" SOC_ATTN_FPGA_VERIFY=1 \
  "$DEST/test-attention-board" > "$RESULTS/attention-numerical.log" 2>&1
grep -q 'ATTENTION BOARD NUMERICAL AND CACHE TESTS PASS' "$RESULTS/attention-numerical.log"

echo 'Running LFM2.5 smoke test with CPU prefill and FPGA decode...'
taskset -c 0 env "${COMMON_ENV[@]}" SOC_ATTN_FPGA_VERIFY=1 \
  "$DEST/llama-cli-attention" \
  -m "$MODEL" -p 'The capital of France is' -n 8 -c 512 -b 512 -ub 8 \
  -t 1 -tb 1 -fa on --temp 0 --seed 1 --single-turn \
  > "$RESULTS/model-smoke.log" 2>&1
grep -q 'soc_gemv: enabled (backend=fpga' "$RESULTS/model-smoke.log"
grep -q 'soc_gemv XRT: .*output_cacheable=1' "$RESULTS/model-smoke.log" || {
  echo "Cacheable output was not enabled; see $RESULTS/model-smoke.log"; exit 1;
}
grep -Eq 'N=1 [1-9][0-9]*, N>1 0' "$RESULTS/model-smoke.log" || {
  echo "Expected FPGA decode GEMV and CPU prefill GEMM; see $RESULTS/model-smoke.log"; exit 1;
}
grep -Eq 'fused SwiGLU[[:space:]]+decode [1-9][0-9]*, prefill 0' "$RESULTS/model-smoke.log" || {
  echo "Expected decode-only FPGA fused SwiGLU; see $RESULTS/model-smoke.log"; exit 1;
}
grep -Eq 'soc_attention: calls=[1-9]' "$RESULTS/model-smoke.log" || {
  echo "LFM2.5 did not use FPGA attention; see $RESULTS/model-smoke.log"; exit 1;
}
echo 'FPGA decode GEMV/SwiGLU, CPU prefill GEMM and FPGA attention smoke test passed'

START_SEC=$(date +%s)
cd /lab1/llama-bench
set +e
taskset -c 0 env "${COMMON_ENV[@]}" SOC_ATTN_FPGA_VERIFY=0 \
  python3 benchmark.py \
    --llama-server "$DEST/llama-server-attention" \
    --model "$MODEL" \
    --threads 1 --item-timeout 3600 --boot-timeout 600 \
    --server-args='-b 512 -ub 8 -tb 1 -fa on' \
    --report --out "$RESULTS/results.json" 2>&1 | tee "$RESULTS/benchmark.log"
STATUS=${PIPESTATUS[0]}
set -e
echo "Benchmark exit: $STATUS"
echo "Elapsed seconds: $(($(date +%s) - START_SEC))"
echo "Results: $RESULTS"
exit "$STATUS"
