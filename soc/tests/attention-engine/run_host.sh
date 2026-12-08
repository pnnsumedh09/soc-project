#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
WORK=$(mktemp -d "${TMPDIR:-/tmp}/attention-tests.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
CXX=${CXX:-c++}
FLAGS=(-std=c++17 -O2 -ffp-contract=off -Wno-unknown-pragmas -DSOC_ATTN_HOST_TEST)
"$CXX" "${FLAGS[@]}" soc/hw/attention/attention.cpp soc/hw/attention/tb.cpp -o "$WORK/kernel"
"$WORK/kernel"
"$CXX" "${FLAGS[@]}" -Iggml/include -Isoc/sw/attention -Isoc/sw/gemv \
 soc/hw/attention/attention.cpp soc/sw/attention/soc_attention.cpp soc/tests/attention-engine/test_cache.cpp -o "$WORK/cache"
"$WORK/cache"
