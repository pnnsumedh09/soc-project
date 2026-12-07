# Optimized decode attention pass profiling

Branch: gemm-q4-f250-attn-pass-profile. Based on the vector-exp branch, but vector exp is explicitly OFF in this diagnostic. Reference settings: direct NEON KQ, register KQ, register V, cached FPGA output, fused SwiGLU and flash attention ON. One CPU core at 300 MHz; unchanged F250 co16_bw hardware.

`SOC_ATTN_PASS_PROFILE=1` enables whole-pass timers only when the existing register KQ/V paths are both active and vector exp is off. It does not enable the old per-pair profiler, disable optimized paths, or change attention arithmetic. Default is off. `SOC_ATTN_PASS_PATH` selects the log file.

Measured phases, summed over query heads within one attention call:

- prepare: per-head query conversion, accumulator initialization, index/pointer setup and loop bookkeeping.
- key_stage: valid-key pointer staging, including mask/row checks.
- kq: register KQ dot products.
- softmax_stage: repeated mask/row checks, score scaling/softcap/mask, scalar exp, sequential denominator updates and V-step staging. This is not exp alone.
- value: register V accumulation with original per-update FP16 rounding.
- normalize: FP16-to-FP32 conversion, optional sinks, final normalization and result copy.

The six phases partition the measured head-loop window. They include timer cost; they exclude function entry setup before the head loop and the final log write. The enclosing call timer includes setup/chunk overhead and partial reduction. `outside` is call minus the head-loop window; reduction is a subset of outside, not an additional cost. Whole-node time includes those and is reported separately. No per-key timestamps or extrapolation. There are six phase boundaries per head. The off/on/on/off comparison quantifies profiling perturbation on the same binary.

Build both CLI and server on Mario with `bash soc/build_attn_passes.sh`. The package includes tests, SHA256SUMS and the board runner. On the board, keep the existing burst-write overlay loaded and run `bash run_attn_passes.sh` as root in the PYNQ environment.

The runner first compares exact graph outputs with timers off/on, including masks, rows, sinks, softcap, F16/F32 and unsupported shapes. Then it runs the same long-prompt decode workload four times, retains the last 32 graphs, and reports CPU operations, FPGA-host stages and the attention-pass breakdown. Pass samples are checked against the attention node name sequence; head chunks are aggregated into one record per attention node. Split-KV reduction is measured separately, including the single-thread split path used at KV length >= 512. These are diagnostic graph timings, not benchmark.py throughput or hardware cycle counters.

Current accepted full benchmark: 9.60 decode tok/s, 41.0% quality. The vector-exp experiment produced no convincing end-to-end gain and remains off. No board results for this new profiler yet.

Local validation: Release and address/undefined-behavior sanitizer builds passed the exact off/on graph checks (leak detection disabled). Synthetic summary checks verified selection of the last 32 graphs, partial-head aggregation fields, FPGA stage reporting and rejection of mismatched attention names. Board validation is pending.
