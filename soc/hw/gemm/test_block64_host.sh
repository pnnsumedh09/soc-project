#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
build=$(mktemp -d "${TMPDIR:-/tmp}/block64-test.XXXXXX")
trap 'rm -rf "$build"' EXIT
for config in block64 row1 row2 q8; do
    bits=4; lanes=16; pes=1; block64=0
    case "$config" in
        block64) block64=1;;
        row2) pes=2;;
        q8) bits=8; lanes=8;;
    esac
    "${CXX:-c++}" -std=c++11 -O1 -g -pthread -fsanitize=address,undefined \
        -ffp-contract=off -Wno-unknown-pragmas -DSOC_GEMM_HW_HOST \
        -DSOC_GEMM_WEIGHT_BITS="$bits" -DSOC_GEMM_LANES="$lanes" \
        -DSOC_GEMM_PES="$pes" -DSOC_GEMM_BLOCK64="$block64" -Isoc/hw/common \
        soc/hw/gemm/gemm.cpp soc/hw/gemm/tb.cpp soc/hw/common/dot_q8_0_core.cpp \
        -o "$build/$config"
    "$build/$config" > "$build/$config.log"
    if [ "$config" = block64 ]; then grep PAIR_ROUNDING "$build/$config.log"; fi
    tail -1 "$build/$config.log"
done
for block64 in 0 1; do
    "${CC:-cc}" -std=c11 -O1 -g -pthread -fsanitize=address,undefined \
        -DSOC_GEMM_WEIGHT_BITS=4 -DSOC_GEMM_BLOCK64="$block64" \
        -Isoc/sw/hal2 -Isoc/sw/repack -Isoc/sw/gemv -Isoc/hw/common \
        soc/tests/test_trace_hal.c soc/sw/hal2/soc_gemv_hal.c soc/sw/gemv/soc_trace.c \
        soc/sw/repack/soc_repack.c \
        -o "$build/hal$block64"
    SOC_GEMV_TRACE=0 SOC_GEMV_BANDWIDTH=0 "$build/hal$block64" > "$build/hal$block64.log" 2>&1
    tail -1 "$build/hal$block64.log"
done
"${CC:-cc}" -std=c11 -O1 -g -fsanitize=address,undefined -ffp-contract=off \
    -DSOC_GEMM_WEIGHT_BITS=4 -Isoc/sw/repack \
    soc/tests/test_block64_layout.c soc/sw/repack/soc_repack.c \
    -o "$build/layout"
"$build/layout"
python3 -m unittest discover -s soc/hw/gemm -p 'test_check*.py'
