#!/usr/bin/env bash
# Full benchmark for the experimental FPGA attention engine.
set -euo pipefail
MODE="${1:-1}"
MODEL="${2:?Pass the same model used in run_attention_engine.py}"
case "$MODE" in 0|1) ;; *) echo "Usage: $0 [0|1] [model.gguf]" >&2; exit 2;; esac
DEST="$(cd "$(dirname "$0")" && pwd)"
if [ -f /etc/profile.d/xrt_setup.sh ]; then . /etc/profile.d/xrt_setup.sh; fi
python3 - <<'CHECK'
import os, subprocess
from pathlib import Path
from pynq import PL, Clocks
assert os.geteuid() == 0, 'Run as root'
assert PL.bitfile_name and PL.bitfile_name.endswith('_co16_bw_attn1.bit'), 'Expected burst-write overlay already loaded'
assert 249 < Clocks.fclk0_mhz < 251, 'Expected F250 PL clock'
assert 299000 <= int(Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq').read_text()) <= 301000, 'Expected CPU at 300 MHz'
p = subprocess.run(['pgrep','-af','[l]lama-(server|cli)'], capture_output=True, text=True)
assert p.returncode == 1, 'Stop existing llama processes first: ' + p.stdout
CHECK
test -f "$MODEL"
test -f "$DEST/ATTENTION_VERIFIED" || { echo 'Run run_attention_engine.py first'; exit 1; }
python3 - "$DEST" "$MODEL" <<'VERIFY'
import hashlib,json,sys
from pathlib import Path
folder,model=map(Path,sys.argv[1:])
record=json.loads((folder/'ATTENTION_VERIFIED').read_text())
assert str(model.resolve())==record['model'], 'Verify this model with run_attention_engine.py first'
assert hashlib.sha256(model.read_bytes()).hexdigest()==record['model_sha256'], 'Model changed after verification'
VERIFY
RESULTS="$(mktemp -d "$DEST/full-benchmark-attention$MODE.XXXXXX")"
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
    SOC_ATTN_PASS_PROFILE=0 SOC_ATTN_REGISTER_VALUE=1 SOC_ATTN_REGISTER_KQ=1 SOC_ATTN_STAGE_KV=1 \
    SOC_ATTN_VECTOR_EXP=0 SOC_ATTN_PAIR_VALUE=1 SOC_ATTN_FPGA="$MODE" SOC_ATTN_FPGA_VERIFY=0 \
    python3 benchmark.py \
    --llama-server "$DEST/llama-server-attention" \
    --model "$MODEL" \
    --threads 1 --item-timeout 600 --boot-timeout 600 \
    --server-args='-b 512 -ub 8 -tb 1 -fa on' \
    --report --out "$RESULTS/results.json" 2>&1 | tee "$RESULTS/benchmark.log"
STATUS=${PIPESTATUS[0]}
echo "Benchmark exit: $STATUS"
echo "Results: $RESULTS"
exit "$STATUS"
