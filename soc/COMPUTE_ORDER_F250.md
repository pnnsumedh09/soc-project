# F250 compute-order cache experiment

Branch: `gemm-q4-f250-compute-order`, based on `f4a23ecf2` (F250 profile).
No diagnostic RTL patches are included.

## Design

The Q4 decode cache stores each group of 16 rows in the order consumed by the
existing compute loop: block 0 of rows 0..15, block 1 of rows 0..15, and so on.
The next group starts after all blocks of the current group. Partial final groups
are compact, without padding rows. Quants and scales use the same block order.
Both hardware loaders still read linear addresses, with lane selection advancing
on every block rather than after a complete row.

Prefill keeps the existing row-major cache and loader traversal. The cache key
includes layout; both entries are allocated lazily and remain available until
cache shutdown. Neither prompt/decode switching nor another token repacks an
unchanged entry. Existing first/last-block stale detection applies separately
to each entry; it is not a whole-matrix mutation detector.

Fused gate/up rows remain gate0, up0, gate1, up1, etc. within each group. Weight
bits, scales, dot arithmetic, block accumulation order, 16 rotating contexts,
FIFO depths (152), and AXI port wiring are unchanged. This is not early CPU
prefetch: weights remain cached in DDR and stream into the PL after each start.

The additional DDR allocation is one quant+scale copy for every matrix used in
both schedules, approximately 200 MB for the previously measured model cache.
First use of each layout incurs packing and device synchronization. Check board
CMA availability before deployment. No extra payload padding or double BRAM
buffer is introduced; actual resource use and timing require synthesis.

## Interface and builds

`GGML_SOC_GEMM_COMPUTE_ORDER=ON` enables the two-layout software cache (Q4 only).
The default is OFF. Hardware accepts row-major jobs as before. For compute-order
jobs, both FPGA backends set bit 30 of N (`SOC_COMPUTE_ORDER_FLAG`). Hardware and
HAL reject this tag unless N=1 and weights are Q4; hardware also requires 16 lanes.
Bit 31 still selects fused SwiGLU. Older F250 hardware rejects the new tag as an
invalid shape before reading the weight buffers.

The new 16-lane hardware artifact suffix is `_co16`:
`gemm_q4_f250_b64_o8_l16_sg_co16.{bit,hwh,xsa}`.
Do not mix the new software option with an old bitstream.

Host checks (no FPGA build):

```bash
bash soc/tests/run_compute_order.sh
```

When ready for Mario synthesis (not run during local implementation):

```bash
python3 -u soc/hw/gemm/sweep_q4.py --mhz 250 --lanes 16
```

Later full implementation and ARM build, after Xilinx 2022.2 is loaded:

```bash
bash soc/build_compute_order_250.sh
```

This writes ARM binaries to `build-compute-order/bin`. The sweep snapshots sources
into a new `ii1-*` directory and prints the final hardware artifact path. The
build checks compute, SwiGLU, and weight/scale loader II=1; routed timing and
RTL co-simulation must pass before deploying.

## Validation status

Local host tests pass for Q4/16, Q4/8 and Q8/8 hardware models, including existing
prefill and fused jobs. New Q4 tests cover partial groups, multiple groups,
144-block rows, and host-only M=1024 with nb=32/144. Ordinary GEMV comparisons
are bit-exact against independent row-major reference arithmetic.

Address/undefined-behavior sanitizers pass for the cache and repacker tests.
Those tests check physical bytes against an independent index formula, native
reference results, fused gate/up order, alternating prefill/decode reuse, and
stale refresh of both layouts. HAL tests cover the new tag and invalid N rejection.

CMake and Xilinx tools are unavailable on the local Mac. Full llama/ARM builds,
HLS scheduling, finite-FIFO RTL behavior, resource use, routed timing, and board
performance are not yet validated. Host HLS streams are unbounded queues, so
host correctness does not establish stall behavior or burst inference.
