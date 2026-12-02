# Q4 300 MHz scheduling experiment

This is an HLS source candidate on `gemm-q4-f150-fpga-debug`, not a validated
300 MHz overlay. The original `gemm-q4-flatten-f150` branch is unchanged.
The existing packaged bitstreams do not incorporate these source changes.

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

## Candidate changes

1. Store accumulators in fixed lane banks instead of shifting all eight values
   every iteration. The lane counter visits 0..7 even for inactive tail lanes,
   so the same bank is read/written every eight iterations. The `DEPENDENCE`
   directives retain true RAW/WAW dependencies at distance 8; they do not
   declare the accumulation independent. Block zero selects a fresh zero and
   initializes each bank before subsequent blocks read it.
2. Request a six-cycle full-DSP FP addition, leaving two cycles in the nominal
   eight-slot feedback budget for selection/storage. This is an experimental
   scheduling request, not proof that the adder or loop meets 300 MHz.
3. Use 8-bit loader block/lane counters and compare the current block index to
   `nb - 1` before incrementing. Legal block indices are 0..151. This removes
   the reported serial increment-then-compare path without changing FIFO order.
4. Replace the integer-to-FP32 cast with a separately pipelined exact conversion.
   A 32-element Q8 dot has magnitude at most 524,288; Q4 is smaller. Every sum
   fits FP32's integer precision. The converter constructs sign, exponent and
   mantissa by normalization, requiring no rounding. Its contract is limited
   to these bounded block sums; it is not a general int32-to-float converter.

There remains one shared dot-product call site, eight accumulator contexts,
the same activation buffers and FIFO depths, and the same AXI/register ABI.
FP32 block accumulation order and disabled contraction are preserved.

AMD documents the directives used here in the Vitis HLS 2022.2 references:
[DEPENDENCE](https://docs.amd.com/r/2022.2-English/ug1399-vitis-hls/pragma-HLS-dependence)
and [BIND_OP](https://docs.amd.com/r/2022.2-English/ug1399-vitis-hls/pragma-HLS-bind_op).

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

Native tests do not validate HLS dependency scheduling, bounded-FIFO stalls,
operator latency, or physical timing. Run the updated testbench through RTL
co-simulation. Inspect compute/converter II, estimated Fmax and any scheduling
warnings before Vivado implementation. A completed export is not proof of
300 MHz timing closure; the routed setup/hold checks must also pass.
