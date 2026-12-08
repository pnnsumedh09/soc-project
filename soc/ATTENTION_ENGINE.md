# Experimental F250 decode attention engine

Branch: gemm-q4-f250-attention-engine. This is a new combined overlay and new
software; the submitted main and accepted overlay are not replaced.

## Supported jobs

One query token, 16 query heads, 8 KV heads, head dimension 64, F32 queries,
F16 K/V, one CPU thread, one sequence, up to 4096 physical KV rows and mask
columns. Token-major KV storage has 1024 bytes per row per K/V tensor.
A shared F16 additive mask and optional I32 physical row mapping are supported.
Negative row indices and negative-infinity mask entries are skipped.
Sinks, ALiBi, softcap, other types/shapes and prefill use the existing CPU path.
Both local LFM2.5 QAD 350M and 230M metadata have the supported 16/8/D64 shape.
Their board performance and quality have not been measured with this engine.

## Datapath and memory

The Q4 GEMV core is retained. The new `soc_attention_hw` floating-point core
uses control base 0xA0010000; GEMV stays at 0xA0000000. Both use PL0 at 250 MHz.
K reads share HP0, V reads share HP1, query/descriptors share HP2, output uses
HP3. SmartConnect arbitrates each port; the HAL serializes the two engines.

K/V remain in CPU storage and in lazy, persistent XRT BO mirrors. On the first
eligible call or cache growth, the visible rows are copied once. Later SET_ROWS
writes mark only changed rows dirty. Generic CPU graph writes and backend host
writes, clears, copies and buffer release invalidate overlapping mirrored rows.
The unit tests exercise warm reuse, single-row overwrite, restore and row maps.
The mirror pool is bounded at 32 entries (typically 12 for six layers). At
512 rows the six-layer K+V mirror uses 6 MiB; at 4096 rows it uses 48 MiB.
CPU cache cleaning/invalidation uses offset-aware XRT sync calls. This is a
mirror, not an assumption that ordinary ggml allocations have DMA addresses.
Direct raw writes bypassing ggml's CPU/backend mutation interfaces are outside
the cache contract and must call ggml_soc_notify_write before changing memory.

One job computes every attention head for one layer. The kernel loads one
physical token row of K and V with contiguous 128-bit reads, reuses KV across
paired query heads, and uses 16 rotating contexts for 16-lane KQ FMA scheduling.
Online softmax updates each head's running maximum and denominator. An
8-lane value update preserves FP16 rounding after rescale and FMA. Output is
normalized and written contiguously as 1024 F32 values. Only one token's K/V,
queries and running state reside on chip; the full cache remains in DDR.
There is no attention/DMA overlap with GEMV in this initial implementation.

The value accumulator has 1024 distinct elements. Each pipeline slot updates
one consecutive group of eight elements, so consecutive slots have no
accumulator dependence. It retains the original bit-level FP16 conversions.
Vitis C simulation showed that its native half conversion flushes the smallest
FP16 subnormal, so that proposed replacement was removed.

## Numerical contract and acceptance

KQ uses the existing NEON reduction order. V retains per-update FP16 rounding;
this is not the rejected FP32-accumulator experiment. HLS exp/FMA/conversion
implementations may still differ from ARM. Native tests are not proof of RTL
or board accuracy. C simulation, RTL co-simulation, exported register checks,
II=1 loop checks, and routed setup/hold checks all gate packaging.

The board runner first runs synthetic cases at 31/256/513 rows with masks,
physical row maps, cache overwrites and restores, then compares every offloaded
attention output against the existing CPU implementation on a real model.
It aborts on nonfinite values or max |actual-reference|/(1+|reference|) > 0.002.
That threshold is a diagnostic bound, not proof of unchanged generated text or
quality. Benchmark quality, outputs and end-to-end throughput decide adoption.
The feature remains opt-in via SOC_ATTN_FPGA=1. Errors for supported jobs abort;
unknown DMA completion retains the process/buffers rather than retrying or
falling back with hardware still active.

## Build on Mario

From this branch, with Xilinx 2022.2 on PATH:

    set -o pipefail
    bash soc/build_attention_engine.sh 2>&1 | tee attention-build.log
    echo "Build exit: ${PIPESTATUS[0]}"

The script snapshots source into a fresh attention-build.XXXXXX, runs portable
kernel/cache tests, exports both IPs with co-simulation, routes the combined
F250 overlay, and builds ARM llama-cli, llama-server and test-attention-board.
It prints ATTENTION PACKAGE only after every stage succeeds. An HLS, numerical,
ABI or timing failure stops the build; do not deploy partial outputs.

If attention IP export has already completed but a later checker failed, set
`SOC_ATTENTION_RESUME_BUILD` to that `attention-build.*` directory and run the
same script. Resume accepts only documentation, build-script, testbench, and
attention-checker changes since that build's source commit. It rechecks the
exported attention IP, then continues with GEMM, routing, and software without
repeating attention synthesis or co-simulation.

Copy that tar.gz to the Mac, disconnect the Mario VPN, copy it to a new board
/tmp/name.XXXXXX folder as xilinx, then extract and copy as root into a new
/soc_final/gemm_board directory. Verify SHA256SUMS after copying.

## Run on the board

As root in the PYNQ Python environment, from the installed package directory:

    python3 run_attention_engine.py --model /absolute/path/model.gguf --benchmark

This verifies hashes, checks for running inference processes and the fixed
300 MHz CPU clock, loads the new combined overlay, runs numerical tests,
then CPU/FPGA/FPGA/CPU decode profiles using one pinned CPU core. Finally it
runs benchmark.py once with CPU attention and once with FPGA attention, using
the same model/binary and no profiling. Omit --benchmark for initial bring-up.
Neither script changes CPU frequency. The existing baseline bitstream remains
on disk for rollback. A new combined bitstream is necessarily required.

## Local status

Portable kernel/reference and cache tests pass. A native ggml build also passes
24 integrated attention comparisons including real SET_ROWS, restore and mask/row
mapping cases. The preceding Mario synthesis reported value_slots II=17 and
16.704 ns because it inferred a distance-one accumulator dependence and placed
manual FP16 round-trip logic on one path. The flat accumulator revision is
now verified at II=1 and 342.47 MHz estimated Fmax. The first RTL co-simulation
attempt failed while creating C test vectors. Its smoke test allocated eight
rows despite 513-row AXI interface depths, a likely cause. The test buffers now match those
depths; RTL co-simulation still needs to be rerun. ARM cross-compilation,
routed resources/timing, RTL co-simulation and board results remain unclaimed.
No throughput claim is made before the board A/B and benchmark.
