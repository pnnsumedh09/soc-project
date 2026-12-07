# Decode attention: reuse the query across KQ scores

Branch: `gemm-q4-f250-attn-register-kq`.
Base: `dec7bfda5` on `gemm-q4-f250-attn-register-value`.
The accepted baseline is 9.56 decode tok/s and 41.0% quality from benchmark.py,
not the short profiling workload. Keep F250 `_co16_bw`, cached output, register
V, direct NEON KQ, flash attention, and one CPU core at 300 MHz.

## Candidate

After register V, the short A/B measured about 55.12 ms of CPU attention and
69.49 ms of FPGA-host work per decode graph. KQ arithmetic and expf remain in
the original score loop. This experiment targets repeated query loads and
per-key dot-function dispatch; it does not claim KQ is the largest remaining
system bottleneck. No new hardware or approximate math is introduced.

For eligible heads, a first pass collects the key pointers that survive the
existing mask and row-index rules. A separate function loads the 64-element
FP32 query into 16 NEON vectors once and computes raw KQ scores across those
keys. Each key retains the original four FP32 FMA accumulators, their sequence,
the `(a+c)+(b+d)` reduction and the original single-chunk double accumulation.

The existing loop consumes those scores in the original order and performs
unchanged scaling, softcap, masking, expf, online maxima and softmax summation.
The validated register V pass then runs as before, retaining FP16 rounding.

The extra pointer/score array uses ordinary CPU heap memory, roughly 8 KiB at
512 KV entries, reused across heads and tokens. Its maximum requested capacity
is 4096 entries (64 KiB), in addition to register V scratch. It is not CMA or a
weight cache. The extra mask/row scan and score staging may offset the benefit;
only the board A/B can determine net performance.

## Selection

`SOC_ATTN_REGISTER_KQ=1` enables the candidate; default is off. It requires:

- AArch64 NEON, F16 keys, DK=64, one query token, one thread, 1..4096 chunk entries.
- The existing direct NEON KQ function actually selected, so F32 query layout
  and arithmetic match. `SOC_ATTN_NEON_KQ=0` retains the original path.
- Reference mode and inner-pair profiling disabled. `SOC_ATTN_PROFILE=1`
  falls back to the original interleaved score path, as with register V.

Prefill, other dimensions, other key types and multiple threads retain their
existing path. The new candidate can coexist with register V; the runner keeps
`SOC_ATTN_REGISTER_VALUE=1`, `SOC_GEMV_OUTPUT_CACHEABLE=1`,
`SOC_ATTN_NEON_KQ=1`, `SOC_ATTN_NEON_VALUE=0` in both modes.

## Checks

Local A53-targeted Clang build on Apple ARM passed:

- Kernel bit checks against the original direct KQ for finite results, infinities
  and signed zero, including unaligned inputs, non-contiguous/reversed key lists,
  empty work, up to 4096 keys, and all FP16 input bit patterns. NaN classification
  must agree; payload bits are not required to agree. Sanitizer instrumentation
  changed which NaN payload propagated in a stress case, without changing finite
  results. This is explicitly excluded from the bit-identity claim.
- Complete attention graphs are bit-identical with the option off/on, with
  register V enabled: F16/F32, masks, row indices, KV=31/256/513, dimension and
  thread fallbacks, and direct NEON KQ disabled.
- ASan/UBSan kernel checks pass.
- Local assembly keeps the query in registers, with no calls or stack spills
  inside the score loop. GCC output and actual A53 performance remain board checks.

The runner performs kernel/graph checks on the board before off/on/on/off CLI
runs. It uses whole-node timing and disables inner timers. The comparison
includes score staging and mask rescanning, not just the dot kernel. A positive
A/B must still be followed by the full benchmark for quality and throughput.

## Build and run

On Mario, from this branch:

```bash
bash soc/build_register_kq.sh
```

The package includes CLI, server, correctness tests and the A/B runner. Transfer
through the Mac and a user-owned /tmp folder, verify SHA256SUMS, install in a new
board directory, then run as root with the current overlay already loaded:

```bash
bash run_register_kq.sh
```

No FPGA reprogramming or CPU frequency changes are performed. Logs start in
/dev/shm and are copied beside the installed package on completion or failure.

## Full board benchmark, December 7, 2026

User-reported result: `/soc_final/gemm_board/q4-f250-register-kq.6qYDwa/full-benchmark.rXtzb0`.
Same F250 co16_bw overlay, one CPU core at 300 MHz, cached output, direct NEON KQ, register V and register KQ enabled; original V rounding and flash attention retained.

- Quality 41.0%, score 20.49/50; section scores 10.5%, 49.5%, 85.0%.
- Decode 9.60 tok/s, prefill 10.14 tok/s; prompt/generated tokens 3827/1069.
- Wall 510.61 s, load 16.49 s, peak RSS 1044.7 MB; TTFT median/p95 3411.5/4091.0 ms; exit 0.
- Prior register V baseline: 9.56 tok/s, 41.0%, 511.83 s. The single-run decode increase is only 0.4%; the diagnostic A/B also showed a small gain.
- This is the latest validated software configuration, not evidence for any subsequent approximation.
