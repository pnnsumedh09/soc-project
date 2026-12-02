# Q4 250 MHz candidate with compute II=1 as an acceptance requirement

Branch: `gemm-q4-f250-ii1`. Software base: `d911d201c` from
`gemm-q4-f150-lfm-submit`, including automatic UIO discovery and flushed stdout
diagnostics. Hardware candidate restored from `gemm-q4-clock-experiments` at
`6ee7b6dac`; the failed indexed-accumulator experiment is not included.

The immediate target is 250 MHz with compute II=1. The broader objective is
the highest routed clock retaining II=1, RTL correctness, and acceptable area.
The first 250 MHz synthesis achieved compute II=2, not the required II=1.
The feedback-bypass revision below awaits HLS measurement. There is no F250
RTL co-simulation, routed timing, or board result. Script defaults are Q4/250 MHz.
The F150 branches are unchanged. Inherited `deploy/` and `submission.json`
still describe F150 artifacts; they are not a packaged F250 submission.

## Measured baseline

At `d6ac10f54`, Mario's Vitis HLS 2022.2 Q4 export passed RTL co-simulation:

- `shared_compute_slots`: II=2, depth=47.
- Quant and scale loaders: II=1, depth=10.
- Output writer: II=1, depth=10.
- Estimated Fmax: 259.54 MHz at a requested 300 MHz.
- HLS totals: 148 BRAM_18K, 32 DSP, 15,477 FF, 15,451 LUT.

The reported dependence ends at the accumulator read on gemm.cpp's original
line 396. Timing warnings identify the loaders' increment/select/compare
feedback chain and the compute loop's 32-bit `sitofp` operation (3.32 ns).
The accumulator warning alone does not establish the internal FP-adder latency.

## Rejected indexed-accumulator candidate

Commit `b665a786b` tried the following accumulator changes:

1. Store accumulators in fixed lane banks instead of shifting all eight values
   every iteration. The lane counter visits 0..7 even for inactive tail lanes,
   so the same bank is read/written every eight iterations. The `DEPENDENCE`
   directives retain true RAW/WAW dependencies at distance 8; they do not
   declare the accumulation independent. Block zero selects a fresh zero and
   initializes each bank before subsequent blocks read it.
2. Request a six-cycle full-DSP FP addition, leaving two cycles in the nominal
   eight-slot feedback budget for selection/storage. This is an experimental
   scheduling request, not proof that the adder or loop meets 300 MHz.
Mario's 300 MHz export passed RTL co-simulation but regressed to compute II=6,
depth=31 and estimated Fmax=157.93 MHz. The scheduler reported a distance-1
dependency on generated `mux_case_038_out` state despite the array directives.
The critical path was mux (0.837 ns), select (0.525 ns), and FP add (4.97 ns):
6.332 ns in total. That build is rejected for performance.

The converter achieved II=1, depth=4, and the loader counter timing warnings
were absent from the supplied filtered critical-path output. This does not
establish a frequency limit for either stage.

## Current candidate

Mario measured `f234f9003` at 250 MHz: compute II=2/depth=39,
converter II=1/depth=3, writer II=1/depth=10, estimated Fmax 280.11 MHz.
The carried dependence names generated accumulator state `accum_16_out`.
The compute critical path is FP addition (2.59 ns), bypass mux (0.489 ns),
and store (0.489 ns). These delays do not establish the FP-adder cycle latency.

The next focused revision moves the inactive/invalid-slot conditional from
`next = condition ? prev + term : prev` to the term input: valid slots compute
the same term, other slots use zero, and every slot performs `prev + term`.
Dot products and activation reads remain guarded. Invalid/inactive slots are
not emitted as valid, and each new accumulation resets at block zero. This
attempts to remove the post-add bypass from feedback; II=1 is not guaranteed.
Native tests include positive/negative zero scales and bitwise output checks.
Both Q4 and Q8 host suites passed with address/undefined-behavior sanitizers,
including tail tiles, invalid-scale draining and valid calls after errors.
Host tests do not verify RTL scheduling or bounded FIFO backpressure.

1. Restore the rotating eight-register accumulator and automatic FP-add binding
   from the working F150 design. Remove the failed indexed-bank dependence
   directives and forced six-cycle adder. Initialize the shift registers so
   initial fill shifts do not read uninitialized floats.
2. Retain 8-bit loader block/lane counters and compare the current block index to
   `nb - 1` before incrementing. Legal block indices are 0..151. This removes
   the reported serial increment-then-compare path without changing FIFO order.
3. Retain the separately pipelined exact integer-to-FP32 conversion.
   A 32-element Q8 dot has magnitude at most 524,288; Q4 is smaller. Every sum
   fits FP32's integer precision. The converter constructs sign, exponent and
   mantissa by normalization, requiring no rounding. Its contract is limited
   to these bounded block sums; it is not a general int32-to-float converter.

There remains one shared dot-product call site, eight accumulator contexts,
the same activation buffers and FIFO depths, and the same AXI/register ABI.
FP32 block accumulation order and disabled contraction are preserved.

AMD documents the directives used by the rejected candidate in the Vitis HLS
2022.2 references:
[DEPENDENCE](https://docs.amd.com/r/2022.2-English/ug1399-vitis-hls/pragma-HLS-dependence)
and [BIND_OP](https://docs.amd.com/r/2022.2-English/ug1399-vitis-hls/pragma-HLS-bind_op).

## Clock selection

First run HLS `stage=synth` at 250 MHz using the commands below. If needed,
screen 150, 187.5, 214.285714 and 300 MHz with the same source. This
runs C simulation and synthesis, without RTL co-simulation or IP export on
every frequency. Each frequency has its own `q4_f<MHz>_b64_o8` work directory.

These frequencies correspond to integer divisors 10, 8, 7, 6 and 5 of the
extracted PS preset's nominal 1500 MHz IOPLL. The build scripts now explicitly
set both PL0 dividers and retain implemented-clock and routed-timing checks.
200 MHz remains available for HLS or a suitable board preset, but the extracted
1500 MHz preset rejects it early: it would require a noninteger divisor of 7.5.

Rank candidates with compute II=1 by their requested frequency and timing
warnings. Run `stage=export` for the best plausible candidate to obtain RTL
co-simulation results and an exported IP, then run Vivado implementation.
If routing fails setup or hold timing, try the next lower candidate. Record
the implemented clock and board correctness/throughput before selecting a
deployment. HLS estimated Fmax is not a routed timing result.

The HLS clock uncertainty is unchanged. Vitis HLS 2022.2 documents a default
27% scheduling margin, which makes its effective scheduling period smaller
than the requested period:
[clock specification](https://docs.amd.com/r/2022.2-English/ug1399-vitis-hls/Specifying-the-Clock-Frequency).

## Next run on Mario

Use a separate worktree so generated F150 files in the submission checkout
cannot be overwritten. One-time setup, after this branch has been pushed:

```sh
cd /misc/scratch/np26753/project/soc-project-fpga-debug
git fetch origin gemm-q4-f250-ii1
git worktree add -b gemm-q4-f250-ii1 \
  /misc/scratch/np26753/project/soc-project-f250 FETCH_HEAD
cd /misc/scratch/np26753/project/soc-project-f250
```

Run only C simulation and synthesis first:

```sh
SOC_GEMM_HW_STAGE=synth \
SOC_GEMM_WEIGHT_BITS=4 \
SOC_GEMM_HW_MHZ=250 \
SOC_GEMM_HW_BURST=64 \
SOC_GEMM_HW_OUTSTANDING=8 \
vitis_hls -f soc/hw/gemm/build_hls.tcl > gemm_q4_f250_synth.log 2>&1
echo "HLS exit: $?"

grep 'Pipelining result' gemm_q4_f250_synth.log |
  grep -E 'shared_compute_slots|block_sum_to_float|load_shared|write_shared'
grep -E 'Estimated Fmax|ERROR:|HLS stage.*completed' \
  gemm_q4_f250_synth.log | tail -n 8
```

Reports are under `soc/hw/hls_work/gemm/q4_f250_b64_o8/solution/syn/report/`.
If compute II exceeds 1, inspect the specific carried dependency before
changing accumulation or forcing operator latency. If synthesis is promising,
run `stage=export` for RTL co-simulation and IP export, followed by Vivado
implementation. The expected implemented period at 250 MHz is 4.000 ns.
Both setup and hold timing must pass before deployment; an HLS Fmax estimate
is not a substitute. Review resource use as well as II and clock frequency.

Future F250 outputs will be `soc/hw/out/gemm_q4_f250_b64_o8.{bit,hwh,xsa}`.
Keep the existing LFM GGUF, software register ABI, and four HP-port connections.
Use tracing for correctness/debugging, then disable it for board throughput
comparisons so logging does not obscure the clock change's effect.

## Validation

Native host tests passed for Q4 and Q8 with AddressSanitizer and UBSan:

- Exhaustive comparison of all 1,048,577 integers in [-524288, 524288]
  against the original FP32 cast.
- Bit-exact matrix results against the existing sequential reference,
  including row tails, N=1/8/9/17, maximum K and loader/FIFO capacities.
- Maximum positive and negative dot products, invalid shapes/scales,
  and a valid invocation after an invalid invocation.

Example host test (repeat with `SOC_GEMM_WEIGHT_BITS=8`):

```sh
clang++ -std=c++11 -O2 -ffp-contract=off -fno-fast-math \
  -fsanitize=address,undefined -fno-omit-frame-pointer \
  -DSOC_GEMM_HW_HOST -DSOC_GEMM_WEIGHT_BITS=4 -Isoc/hw/common \
  soc/hw/gemm/gemm.cpp soc/hw/gemm/tb.cpp soc/hw/common/dot_q8_0_core.cpp \
  -o /tmp/gemm-q4-host
/tmp/gemm-q4-host
```

Native tests do not validate HLS scheduling, bounded-FIFO stalls,
operator latency, or physical timing. Run the updated testbench through RTL
co-simulation. Inspect compute/converter II, estimated Fmax and any scheduling
warnings before Vivado implementation. A completed export is not proof of
300 MHz timing closure; the routed setup/hold checks must also pass.
