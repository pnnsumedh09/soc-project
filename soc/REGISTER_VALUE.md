# Decode attention: keep the rounded V accumulator in registers

Base: `46e68e171` on `gemm-q4-f250-cached-output`.
Experiment branch: `gemm-q4-f250-attn-register-value`.
Use the existing F250 `_co16_bw` bitstream, cached output, one CPU core at
300 MHz, direct NEON KQ and the original FP16 attention accumulator semantics.
No FPGA or HAL changes are included.

## Evidence and scope

The user's latest short diagnostic (not benchmark.py throughput) measured:

| Mean per decode graph, last 32 | Inner attention timers disabled |
| --- | ---: |
| Graph | 151.482 ms |
| CPU | 81.602 ms |
| FPGA-host | 69.469 ms |
| CPU FLASH_ATTN_EXT | 72.990 ms |
| CPU MUL | 3.162 ms |
| CPU SSM_CONV | 1.518 ms |

Attention accounts for about 48.2% of graph time and 89.4% of CPU time in this
long-prompt workload. Sampled V phase estimates exceeded KQ and softmax at
both strides, but the extrapolated phase sum exceeded full attention time.
They rank candidates; they are not an exact time partition. Both DK and DV
were 64, with 16 query rows and 256/512 KV columns.

Board evidence path supplied by the user:
`/soc_final/gemm_board/q4-f250-cached-output.IBuA8O/next-decode.cchtxecx`.

## Change

The current V path already uses NEON, but stores its running FP16 vector in
scratch memory between KV entries while KQ and expf run. This experiment:

1. Computes scores, online maxima, scale factors and the softmax sum in the
   same order, with the same KQ and expf implementations.
2. Records a V pointer, rescale factor (or sentinel), and contribution weight
   for each unmasked valid KV entry.
3. Runs a separate 64-element V loop, retaining eight 128-bit FP16 vectors
   in registers and writing the final accumulator once per query head.

Every rescale is still FP32 multiply followed by FP16 rounding. Every update
is still FP32 FMA followed by FP16 rounding. A rescale and update retain their
separate rounding points. This is not the earlier FP32 accumulator experiment.
Final normalization, sinks and split-KV reduction use the original code.

The reused thread-local staging vector requests up to 64 KiB at 4096 KV
entries; typical 512-entry staging is 8 KiB. It is ordinary CPU heap memory,
not a second weight cache or CMA allocation. Staging traffic may offset the
removed accumulator traffic, so board speedup is not assumed.

Enable only with `SOC_ATTN_REGISTER_VALUE=1` (default off). Selection requires
A53-compatible AArch64 NEON without native FP16 vector arithmetic, F16 V,
DV=64, one query token, one thread, and 1..4096 KV entries in the chunk.
Unsupported shapes, prefill, FP32 V, reference mode and multiple threads use the old path.
`SOC_ATTN_NEON_VALUE=1` also retains the previous separate FP32 experiment.

The old per-pair attention profiler assumes interleaved KQ/softmax/V and is
incompatible with this two-pass schedule: `SOC_ATTN_PROFILE=1` selects the
original path. Use `SOC_ATTN_PROFILE=0` with whole-node `SOC_LLM_PROFILE`
measurements for this A/B; the runner enforces and checks actual selection.

## Validation and remaining checks

Local Clang A53-targeted build on Apple ARM:

- Bit-identical 64-element kernel results against ggml's original F16 scale/MAD,
  including every FP16 input bit pattern, repeated updates, rescaling, empty
  work, unaligned buffers and 4096-entry sequences.
- Whole attention graphs bit-identical with the switch off/on: F16/F32 caches,
  masks, indexed KV rows, KV lengths 31/256/513, and fallback shapes/threads.
- ASan/UBSan kernel checks; no bounds or undefined-behavior failures.
- Local generated V-loop assembly contains no function calls or accumulator
  stack spills inside the loop. Callee-save register stores occur at entry/exit.
  Mario GCC output and actual Cortex-A53 throughput still require board testing.

The board runner executes the same bit-identical kernel and graph tests before
inference. It then runs off/on/on/off, with cacheable output enabled in all runs,
inner attention timers disabled and whole-node logging enabled. It prints mean
last-32 decode graph and CPU operation times. Both CLI and server are packaged
so a full benchmark can follow if the A/B helps. The tests cannot establish
full-benchmark quality; retain the accepted baseline until it passes too.

## Build and run

On Mario, from this branch:

```bash
bash soc/build_register_value.sh
```

Transfer/extract the printed tar.gz through a user-owned /tmp directory on the
board, verify SHA256SUMS and install in a separate board directory. As root:

```bash
bash run_register_value.sh
```

No FPGA reprogramming or CPU frequency change is performed. Timing logs are
written in /dev/shm and copied beside the package even if a later run fails.

## Board validation reported December 7, 2026

The user supplied a successful board correctness/A/B run at
`/soc_final/gemm_board/q4-f250-register-value.3kbw3w/register-value.v6jq8_1v`.
The CPU attention graph tests were bit-identical. Mean of the two runs per mode:

| Per decode graph | Register V off | Register V on |
| --- | ---: | ---: |
| Wall | 151.702 ms | 133.484 ms |
| CPU attention | 73.558 ms | 55.119 ms |
| FPGA-host | 69.319 ms | 69.487 ms |

Full benchmark.py result at
`/soc_final/gemm_board/q4-f250-register-value.3kbw3w/full-benchmark.Ce7pjs`:

| Metric | Result |
| --- | ---: |
| Quality | 41.0% (20.49/50) |
| Decode | 9.56 tok/s |
| Prefill | 10.12 tok/s |
| TTFT median / p95 | 3413.8 / 4068.5 ms |
| Prompt / generated tokens | 3827 / 1069 |
| Wall | 511.83 s |
| Peak RSS | 1049.9 MB |
| Exit | 0 |

The scores and token counts match the accepted cached-output benchmark. Decode
improved 8.0% over 8.85 tok/s. This is the accepted runtime configuration with
`SOC_ATTN_REGISTER_VALUE=1` and `SOC_GEMV_OUTPUT_CACHEABLE=1`; source defaults
remain off. Figures are transcribed from user-provided output, not fetched raw
board artifacts. Preserve this baseline while testing register KQ.
