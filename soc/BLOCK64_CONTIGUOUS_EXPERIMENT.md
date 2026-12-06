# Block64 contiguous-stream experiment

Branch: `gemm-q4-block64-contiguous-experiment`
Base: `3a44e3380` (`gemm-q4-swiglu-block64-dualhp`)

This experiment keeps the two Q4 dot units and 300 MHz target. It changes the Q4 weight cache to a padded layout with separate halves for the two HP readers. During decode (`N=1`), each reader consumes a single contiguous weight and scale stream. The GEMM (`N>1`) path reads the same layout in row order. The Q4 values and scales are unchanged; the two dot contributions are still added before one rotating accumulator.

## Validation

- Host Q4/Q8 and HAL tests passed, including the block64 layout test.
- Vitis C simulation and RTL co-simulation passed. The weight loaders and `block64_compute_slots` reached II=1. HLS estimated Fmax was 301.20 MHz.
- The first Vivado route missed setup by 0.011 ns. With `Performance_ExtraTimingOpt`, the routed 299.997 MHz build met setup WNS +0.025 ns and hold WHS +0.012 ns.
- Board verification passed: 446 FPGA calls, zero eligible-job CPU fallbacks, 109 verified fused SwiGLU jobs, and a maximum ordinary GEMV absolute difference of 5.72e-06.

## Board results

All runs used `LFM2-fast-4608.gguf`, one server thread, `-b 512 -ub 8`, FPGA strict mode, and SwiGLU fusion. Full-benchmark tracing and verification were disabled.

| Design | Quality | Prefill | Decode | Wall time | Generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| F250 single dot unit | 41.0% | 9.39 tok/s | 7.52 tok/s | 570.7 s | 1,069 |
| F300 two dot units, original layout | 39.9% | 13.94 tok/s | 3.84 tok/s | 576.35 s | 1,063 |
| F300 two dot units, contiguous layout | 39.9% | 10.15 tok/s | 7.65 tok/s | 538.3 s | 1,063 |

The contiguous layout repairs the original F300 decode regression: 7.65 versus 3.84 tok/s. Against the F250 single-unit design, decode improves only 1.7%, prefill improves 8.1%, and the full benchmark takes 5.7% less wall time. The F250 run scored 1.1 percentage points higher. Its generated-token count differs by six, so wall times are not a perfectly isolated hardware comparison. The F300 pair changes floating-point addition order; item-level output differences have not been attributed to that change.

The short low-trace F300 contiguous run reported 1,356 successful FPGA calls, zero eligible-job fallbacks, and 4.026 s of backend time. Its `hal_submit_wait` was 3.446 s. These host measurements include register work and polling. There are no AXI stall or byte counters, so they cannot identify the hardware bottleneck. The new GEMM loader jumps between chunks in the padded layout when `K > 1024`; that is a plausible reason for the lower prefill rate versus the original F300 layout, but it has not been isolated with matched per-call timings.

For the current project baseline, retain F250. The added dot unit has not shown a useful decode gain over F250 relative to its extra hardware and tighter timing.

## Artifacts and reproducibility

- Mario build worktree: `/misc/scratch/np26753/project/soc-project-block64-contig`
- Mario build command: `soc/build_block64_300.sh`
- Mario bitstream stem: `soc/hw/out/gemm_q4_f300_b64_o8_l16_sg_block64_dualhp_contig`
- Board installation: `/soc_final/gemm_board/q4-f300-block64-contig/`
- Board full result: `fast4608-full.json` in that directory
- F250 board result: `/soc_final/gemm_board/q4-f250-swiglu-board/fast4608-f250-full.json`

The matching F300 bitstream, HWH, and ARM binaries were generated on Mario and installed on the board. They have not yet been copied into this Mac worktree. The inherited `deploy/` files and `submission.json` still describe F150 and must not be used to deploy or submit this experiment.
