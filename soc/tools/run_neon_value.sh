#!/usr/bin/env bash
# Same binary and overlay for both paths. No FPGA reprogramming.
set -euo pipefail
PACKAGE="$(cd "$(dirname "$0")" && pwd)"
BINARY="$PACKAGE/llama-cli-neon-value"
MODEL="${SOC_ATTN_MODEL:-/soc_final/gemm_board/q4-f250-swiglu-board/LFM2-fast-4608.gguf}"
MODE="${SOC_VALUE_MODE:-profile}"
case "$MODE" in throughput) PROFILE=0;; profile) PROFILE=1;; *) echo 'SOC_VALUE_MODE must be throughput or profile'; exit 2;; esac
if [ -f /etc/profile.d/xrt_setup.sh ]; then . /etc/profile.d/xrt_setup.sh; fi
python3 "$PACKAGE/check_neon_value.py"
python3 - <<'PY'
from pynq import PL, Clocks
print('Loaded:', PL.bitfile_name, 'PL0 MHz:', Clocks.fclk0_mhz)
assert PL.bitfile_name and PL.bitfile_name.endswith('_co16.bit'), 'Load F250 co16 first'
assert 249 < Clocks.fclk0_mhz < 251, 'Expected F250 clock'
PY
RUN="$(mktemp -d /dev/shm/co16-neon-value.XXXXXX)"
DEST="$PACKAGE/$(basename "$RUN")"
# Keep completed logs even when a subsequent run fails.
trap 'mkdir -p "$DEST"; cp -a "$RUN"/. "$DEST"/; echo "SAVED RESULTS: $DEST"' EXIT
PROMPT="$(python3 -c 'print("Explain how a compiler turns source code into a program. " * 20)')"
echo "Mode: $MODE; RAM results: $RUN"
INDEX=0
for ENABLE in 0 1 1 0; do
    INDEX=$((INDEX+1))
    OUT="$RUN/$INDEX-neon-$ENABLE"
    mkdir "$OUT"
    echo "Run $INDEX: SOC_ATTN_NEON_VALUE=$ENABLE (KQ=1) mode=$MODE"
    env SOC_GEMV=1 SOC_GEMV_BACKEND=fpga SOC_GEMV_STRICT=1 SOC_SWIGLU=1 \
        SOC_GEMV_VERIFY=0 SOC_GEMV_STATS=1 SOC_GEMV_TRACE=0 SOC_GEMV_PROFILE=0 SOC_GEMV_BANDWIDTH=0 \
        SOC_LLM_PROFILE="$PROFILE" SOC_LLM_PROFILE_NODES=0 SOC_LLM_PROFILE_PATH="$OUT/layers.log" \
        SOC_ATTN_PROFILE="$PROFILE" SOC_ATTN_PROFILE_STRIDE=128 SOC_ATTN_PROFILE_PATH="$OUT/attention.log" \
        SOC_ATTN_NEON_KQ=1 SOC_ATTN_NEON_VALUE="$ENABLE" \
        python3 -c 'import subprocess,sys,time; start=time.perf_counter(); result=subprocess.run(sys.argv[1:]); print("PROCESS_ELAPSED_SECONDS=%.6f" % (time.perf_counter()-start), flush=True); sys.exit(result.returncode)' \
        taskset -c 0 "$BINARY" -m "$MODEL" -p "$PROMPT" \
        -n 16 -c 512 -b 512 -ub 8 -t 1 -tb 1 --temp 0 --seed 1 --single-turn --perf \
        > "$OUT/cli.log" 2>&1
    grep -q 'soc_attn: direct NEON KQ selected' "$OUT/cli.log"
    if [ "$ENABLE" = 1 ]; then grep -q 'soc_attn: NEON value with FP32 accumulator selected' "$OUT/cli.log"; fi
    grep -Eq 'CPU fallbacks[[:space:]]+0([^0-9]|$)' "$OUT/cli.log"
    grep -Eq 'fused SwiGLU.*decode[[:space:]]+[1-9]' "$OUT/cli.log"
    grep -E 'Prompt:|Generation:|fused SwiGLU|CPU fallbacks' "$OUT/cli.log"
    if [ "$PROFILE" = 1 ]; then grep -q 'event=ATTENTION' "$OUT/attention.log"; fi
done
python3 "$PACKAGE/summarize_neon_value.py" "$RUN" | tee "$RUN/summary.txt"
