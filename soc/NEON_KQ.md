# Direct NEON KQ experiment

This document describes the original experiment. On the defaults branch, see
NEON_DEFAULTS.md: KQ is enabled by default and FP32 V remains disabled.

Software-only branch `gemm-q4-f250-neon-kq`, based on attention profiling.
Use the existing F250 compute-order `_co16.bit` overlay. No HAL, cache layout,
FPGA, softmax, or V accumulation change.

`SOC_ATTN_NEON_KQ=1` selects the direct FP16-key / FP32-query dot in CPU flash
attention on AArch64 NEON builds with FP32 FMA and half conversion support.
Unset or `0` selects the original kernel. Other K types keep their original
kernel. Selection occurs outside the KV loop. This applies to eligible decode
and prefill attention calls, not other GEMV operations.

The new dot widens four keys in NEON registers and accumulates using FP32 FMA.
It avoids the 64-float temporary and nested F32 dot call. It keeps 64-element
chunks, four accumulators, the existing reduction tree, and double accumulation
across chunks. It does not require FP16 vector arithmetic or ARM dot-product
instructions. Numerical equality is tested, not guaranteed for every input.

## Build on Mario

Run `bash soc/build_neon_kq.sh`. This builds the ARM CLI plus two standalone
correctness executables, and prints a checksummed package path. The test build
uses an emulated GEMV backend and does not access the FPGA. Production CLI uses
XRT and the same cross-toolchain and options as the previous profile binary.

## Board

Extract into a new user-owned `/tmp/name.XXXXXX` directory, verify SHA256SUMS,
then copy to a separate permanent directory as root. Keep old binaries.
In the root PYNQ environment, run `bash run_neon_kq.sh` from that directory.
The script checks the loaded overlay without reprogramming it, runs correctness
checks, and runs the same CLI with the switch off/on/on/off. All four runs use
core 0, one thread, fused SwiGLU, identical prompt/model/options, and no profiling.
Logs are initially in RAM and copied beside the script on exit.

For a separate diagnostic comparison, use
`SOC_KQ_MODE=profile bash run_neon_kq.sh` (layer profiling plus stride-128 attention
sampling). Do not compare its throughput against the unprofiled runs. Use full
attention wall time and graph time as primary diagnostics; extrapolated phase
samples include timer overhead. If token sequences differ, compare fixed-shape
kernel timings before interpreting token-rate differences.

Acceptance requires passing the ARM correctness tests, preserved fusion and
zero eligible-job fallbacks, a repeatable unprofiled throughput gain, and the
full quality benchmark before promotion. Board speedup is not yet established.

## Local validation

`python3 soc/tests/run_attn_profile.py --cmake /path/to/cmake` on native ARM64
builds the real CPU kernels. Tests cover dot lengths 1..256 including tails,
unaligned vector starts, dynamic range, cancellation, F16/F32 KV attention,
masked/invalid rows, split-KV, single/multiple threads and prefill. The package's
`python3 check_neon_kq.py` repeats dot and attention comparisons on the A53.
