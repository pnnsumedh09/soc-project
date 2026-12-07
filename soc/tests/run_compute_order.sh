#!/usr/bin/env bash
# Host checks only: no Xilinx tools or board access.
set -euo pipefail
cd "$(dirname "$0")/../.."
BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/soc-compute-order.XXXXXX")"
trap 'rm -rf "$BUILD_DIR"' EXIT
CC="${CC:-cc}"
CXX="${CXX:-c++}"
"$CC" -std=c11 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -ffp-contract=off \
    -DSOC_GEMM_WEIGHT_BITS=4 -DSOC_GEMM_COMPUTE_ORDER=1 \
    -I ggml/include -I soc/sw/repack -I soc/sw/gemv \
    soc/tests/test_compute_order.c soc/sw/repack/soc_repack.c \
    soc/sw/gemv/soc_gemv.c soc/sw/gemv/soc_gemv_backend_emul.c \
    soc/sw/gemv/soc_trace.c -o "$BUILD_DIR/cache" -lpthread -lm
"$BUILD_DIR/cache"
for variant in 4:16 4:8 8:8; do
    "$CXX" -std=c++11 -O2 -ffp-contract=off -DSOC_GEMM_HW_HOST \
        -DSOC_GEMM_WEIGHT_BITS="${variant%:*}" -DSOC_GEMM_LANES="${variant#*:}" \
        -I soc/hw/common soc/hw/gemm/gemm.cpp soc/hw/gemm/tb.cpp \
        soc/hw/common/dot_q8_0_core.cpp -o "$BUILD_DIR/hls"
    "$BUILD_DIR/hls"
    "$CXX" -std=c++11 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
        -ffp-contract=off -DSOC_GEMM_HW_HOST \
        -DSOC_GEMM_WEIGHT_BITS="${variant%:*}" -DSOC_GEMM_LANES="${variant#*:}" \
        -I soc/hw/common soc/tests/test_decode_writer.cpp \
        soc/hw/common/dot_q8_0_core.cpp -o "$BUILD_DIR/writer"
    "$BUILD_DIR/writer"
done
"$CC" -std=c11 -O2 -Wall -Wextra -Werror -DSOC_GEMM_WEIGHT_BITS=4 \
    -I soc/sw/gemv -I soc/sw/hal2 -I soc/sw/repack -I soc/hw/common \
    soc/tests/test_trace_hal.c soc/sw/hal2/soc_gemv_hal.c soc/sw/gemv/soc_trace.c \
    -o "$BUILD_DIR/hal" -lpthread
SOC_GEMV_TRACE=0 SOC_GEMV_BANDWIDTH=0 "$BUILD_DIR/hal"
