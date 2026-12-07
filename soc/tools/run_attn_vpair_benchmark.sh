#!/usr/bin/env bash
# Full benchmark for the bit-identical paired-V experiment.
set -euo pipefail
MODE="${1:-1}"
MODEL="${2:-/soc_final/gemm_board/q4-f250-swiglu-board/LFM2-fast-4608.gguf}"
case "$MODE" in 0|1) ;; *) echo "Usage: $0 [0|1] [model.gguf]" >&2; exit 2;; esac
DEST="$(cd "$(dirname "$0")" && pwd)"
if [ -f /etc/profile.d/xrt_setup.sh ]; then . /etc/profile.d/xrt_setup.sh; fi
python3 - <<'CHECK'
import os, subprocess
from pathlib import Path
from pynq import PL, Clocks
assert os.geteuid() == 0, 'Run as root'
assert PL.bitfile_name and PL.bitfile_name.endswith('_co16_bw.bit'), 'Expected burst-write overlay already loaded'
assert 249 < Clocks.fclk0_mhz < 251, 'Expected F250 PL clock'
assert 299000 <= int(Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq').read_text()) <= 301000, 'Expected CPU at 300 MHz'
p = subprocess.run(['pgrep','-af','[l]lama-(server|cli)'], capture_output=True, text=True)
assert p.returncode == 1, 'Stop existing llama processes first: ' + p.stdout
CHECK
test -f "$MODEL"
RESULTS="$(mktemp -d "$DEST/full-benchmark-pair$MODE.XXXXXX")"
cd /lab1/llama-bench
set +e
taskset -c 0 env \
    -u SOC_DECODE_PROFILE_PATH -u SOC_LLM_PROFILE_PATH -u SOC_ATTN_PROFILE_PATH \
    SOC_GEMV=1 SOC_GEMV_BACKEND=fpga SOC_GEMV_STRICT=1 \
    SOC_SWIGLU=1 SOC_GEMV_OUTPUT_CACHEABLE=1 \
    SOC_GEMV_VERIFY=0 SOC_GEMV_STATS=1 \
    SOC_GEMV_TRACE=0 SOC_GEMV_PROFILE=0 SOC_GEMV_BANDWIDTH=0 \
    SOC_LLM_PROFILE=0 SOC_LLM_PROFILE_NODES=0 SOC_ATTN_PROFILE=0 \
    SOC_ATTN_NEON_KQ=1 SOC_ATTN_NEON_VALUE=0 \
    SOC_ATTN_REGISTER_VALUE=1 SOC_ATTN_REGISTER_KQ=1 SOC_ATTN_STAGE_KV=1 \
    SOC_ATTN_VECTOR_EXP=0 SOC_ATTN_PAIR_VALUE="$MODE" \
    python3 benchmark.py \
    --llama-server "$DEST/llama-server-attn-vpair" \
    --model "$MODEL" \
    --threads 1 --item-timeout 600 --boot-timeout 600 \
    --server-args='-b 512 -ub 8 -tb 1 -fa on' \
    --report --out "$RESULTS/results.json" 2>&1 | tee "$RESULTS/benchmark.log"
STATUS=${PIPESTATUS[0]}
echo "Benchmark exit: $STATUS"
echo "Results: $RESULTS"
exit "$STATUS"
