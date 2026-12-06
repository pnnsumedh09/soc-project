#!/usr/bin/env bash
set -euo pipefail
INSTALL="${SOC_ATTN_INSTALL:-/soc_final/gemm_board/q4-f250-compute-order}"
BINARY="$INSTALL/llama-cli-attn-profile"
MODEL="${SOC_ATTN_MODEL:-/soc_final/gemm_board/q4-f250-swiglu-board/LFM2-fast-4608.gguf}"
test -x "$BINARY"
test -r "$MODEL"
if [ -f /etc/profile.d/xrt_setup.sh ]; then . /etc/profile.d/xrt_setup.sh; fi
python3 - <<'PY'
from pynq import PL, Clocks
print('Loaded:', PL.bitfile_name, 'PL0 MHz:', Clocks.fclk0_mhz)
assert PL.bitfile_name and PL.bitfile_name.endswith('_co16.bit'), 'Load the matching F250 co16 overlay first'
assert 249 < Clocks.fclk0_mhz < 251, 'Expected F250 clock'
PY
RUN="$(mktemp -d /dev/shm/co16-attn-profile.XXXXXX)"
PROMPT="$(python3 -c 'print("Explain how a compiler turns source code into a program. " * 20)')"
echo "RAM results: $RUN"
for STRIDE in 0 32 128; do
    OUT="$RUN/stride-$STRIDE"
    mkdir "$OUT"
    ENABLE=1
    SAMPLE="$STRIDE"
    if [ "$STRIDE" = 0 ]; then ENABLE=0; SAMPLE=32; fi
    echo "Running single-thread decode, sample stride $STRIDE (0 = disabled)"
    env SOC_GEMV=1 SOC_GEMV_BACKEND=fpga SOC_GEMV_STRICT=1 SOC_SWIGLU=1 \
        SOC_GEMV_VERIFY=0 SOC_GEMV_STATS=1 SOC_GEMV_TRACE=0 SOC_GEMV_PROFILE=0 SOC_GEMV_BANDWIDTH=0 \
        SOC_LLM_PROFILE=1 SOC_LLM_PROFILE_NODES=0 SOC_LLM_PROFILE_PATH="$OUT/layers.log" \
        SOC_ATTN_PROFILE="$ENABLE" SOC_ATTN_PROFILE_STRIDE="$SAMPLE" SOC_ATTN_PROFILE_PATH="$OUT/attention.log" \
        taskset -c 0 "$BINARY" -m "$MODEL" -p "$PROMPT" \
        -n 16 -c 512 -b 512 -ub 8 -t 1 -tb 1 --temp 0 --seed 1 --single-turn \
        > "$OUT/cli.log" 2>&1
    echo "CLI exit: 0"
    grep -q 'event=GRAPH' "$OUT/layers.log"
    if ! grep -Eq 'fused SwiGLU.*decode[[:space:]]+[1-9]' "$OUT/cli.log"; then
        echo "Fused decode was not observed; inspect $OUT/cli.log" >&2
        exit 1
    fi
    if [ "$ENABLE" = 1 ]; then
        grep -q 'event=ATTENTION' "$OUT/attention.log"
    fi
done
DEST="$INSTALL/$(basename "$RUN")"
mkdir "$DEST"
cp -a "$RUN"/. "$DEST"/
python3 "$INSTALL/summarize_attn_profile.py" "$DEST" | tee "$DEST/summary.txt"
echo "SAVED RESULTS: $DEST"
