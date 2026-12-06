# NEON V accumulation experiment

This document describes the original experiment. On the defaults branch, see
NEON_DEFAULTS.md: KQ is enabled by default and FP32 V remains disabled.

Branch: gemm-q4-f250-neon-value, based on gemm-q4-f250-neon-kq.
Software only; retain the F250 co16 bitstream, HAL and weight cache layouts.

The existing A53 V update already uses NEON. It widens FP16 V and the FP16
running accumulator, performs FP32 FMA, then narrows the result to FP16 on every
KV update. A Cortex-A53-targeted Clang assembly check confirms these conversions.
This is not inspection of Mario GCC's final linked binary.

SOC_ATTN_NEON_VALUE=1 retains the running accumulator in existing FP32 scratch,
widening only the incoming FP16 V cache values. New softmax maxima rescale the
FP32 accumulator using the existing F32 scale kernel. The V cache stays FP16,
and no extra workspace allocation or cache copy is introduced. This changes
intermediate rounding and can change model outputs. Default/unset/0 retains the
old path. Non-F16 V and unsupported architectures retain existing behavior.

Keep SOC_ATTN_NEON_KQ=1 in both comparison arms. The two switches are independent.
The V experiment applies to eligible decode and prefill attention operations.

## Validation

Native ARM tests compiled with -mcpu=cortex-a53 pass repeated accumulation and
rescale tests, tails, unaligned starts, and full attention at head sizes 64/96/128,
KV lengths 31/256/513, masks/invalid rows, split-KV, one/two threads and prefill.
The reference uses the exact same half-rounded V values stored in F32, with
K/Q, masks, and other attention settings unchanged. Maximum observed reference
difference was 5.07e-7. Difference versus the old FP16 running accumulator reached
0.00743 in these synthetic attention tests. Bit-identical output is not expected.
These tests do not establish model quality or A53 speedup.

## Mario and board

Run `bash soc/build_neon_value.sh` on Mario. The software-only package contains
llama-cli-neon-value, correctness tests, runner and automatic summary script.
Stage in /tmp as xilinx, verify SHA256SUMS, then install into a separate board
directory as root. Do not overwrite previous binaries or reprogram the FPGA.

In the root PYNQ environment, run `bash run_neon_value.sh`. It first executes
correctness tests, checks the loaded co16 overlay, then runs V off/on/on/off with
KQ on throughout, core 0, one CPU thread and fused SwiGLU. The default is profile
mode with the same layer and stride-128 attention profiling in all four runs.
The final table reports the last eight decode graphs and last 48 attention calls.

`SOC_VALUE_MODE=throughput bash run_neon_value.sh` disables layer and attention
profiling. --perf requests libllama timings; process elapsed time is also always
recorded, including model loading/prefill. Do not call process elapsed time decode
latency. Check output/token differences before attributing throughput changes to
the kernel. A full quality/performance benchmark is required before promotion.

No ARM board speedup or benchmark quality result is available yet.
