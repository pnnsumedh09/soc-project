# Block64 dual-HP synthesis experiment

Branch: `gemm-q4-swiglu-block64-dualhp`, based on the two-row-PE branch.
Enable with `SOC_GEMM_BLOCK64=1`, Q4, LANES=16, PES=1. Here PES=1 means
one row accumulator pipeline; that pipeline contains TWO 32-element dot units.
The previous row-parallel designs remain selectable with BLOCK64=0.

## Schedule and memory

- Keep the existing row-major quant and FP16 scale allocations unchanged.
- Each compute slot consumes adjacent blocks b and b+1 of one row. Preserve
  independent scales. Add each block pair before the accumulator:
  `prev + (term0 + term1)`. This intentionally changes FP32 rounding.
- Decode rotates 16 rows. Multi-token GEMM rotates 16 columns and reuses each
  row's weights. An odd last block uses one dot unit.
- For each group, load 32-block row chunks. HP0 loads blocks 0..15 of each
  chunk, HP1 loads blocks 16..31, each in contiguous address order.
- An assembler places both halves and scales into a tile. Compute reads two
  adjacent block entries per slot. It holds that tile until the chunk finishes.
- A depth-two Vitis stream-of-blocks supplies ping-pong ownership: one bank
  can be filled while compute owns the other. This uses the documented Vitis
  2022.2 `hls_streamofblocks.h` API. No bank is overwritten while in use.
- Full decode-bank payload is 16 rows * 32 blocks * 18 bytes = 9 KiB; two
  banks total 18 KiB. This is payload, NOT an HLS BRAM utilization prediction.
  AXI buffers, activation banks, padding and other storage add resources.
- Scalar producer FIFOs provide backpressure; freed individual FIFO slots do
  not select a different row to load. The loader follows the chunk schedule.

| HP port | AXI masters |
| --- | --- |
| HP0 | weights |
| HP1 | weights_b |
| HP2 | scales, scales_b, activation (3-input SmartConnect) |
| HP3 | output_r |

Both weight addresses point to the same quant allocation. Both scale addresses
point to the same scale allocation. The loaders select disjoint block ranges.
The scale pointers retain the original uint16 interface with burst directives;
verify inferred scale transfers and HP2 arbitration in RTL before asserting
full utilization. HP0 and HP1 share physical DDR bandwidth.

For a full decode tile, ideal load and compute work are each 256 slots.
Startup, burst latency, pipeline drain/refill, arbitration, short tails and tile
handoffs add overhead. This design does NOT guarantee bubble-free computation,
2x application speed or a particular clock frequency. Measure these on Mario.

## Software ABI

Original offsets remain unchanged. Additional read-only pointers:

- 0x70/0x74: second weight address (same as 0x10/0x14).
- 0x80/0x84: second scale address (same as 0x20/0x24).
- N bit 30: required block64 ABI marker. Bit 31 remains fused SwiGLU.

Build the board application with `-DGGML_SOC_GEMM_BLOCK64=ON` and
`-DGGML_SOC_GEMM_WEIGHT_BITS=4`. The HAL supplies both aliases and the marker.
Old software/new hardware and new software/old hardware reject the mismatched
N command before memory access. Do not change board software for HLS-only runs.

## Validation and commands

Local checks (no Vitis required):

```bash
bash soc/hw/gemm/test_block64_host.sh
```

This runs sanitized numerical tests for block64, the previous Q4 one/two-row
PE variants and Q8; HAL ABI/completion/error tests; report-parser tests.
The block64 host model uses concurrent threads, bounded FIFOs and exactly two
owned tile banks. It checks functional ordering/backpressure, not RTL timing
or DDR behavior. Block64 GEMM is bitwise checked against a pair-first reference and also
compared against the original summation using a rounding-error bound. SwiGLU
uses its existing tolerance against the pair-first reference; its reference
change is also checked against that tolerance. Vitis C simulation uses the real Vitis libraries instead.

After loading Xilinx 2022.2 on Mario, run synthesis only:

```bash
python3 -u soc/hw/gemm/sweep_q4.py --block64 --mhz 250 275 300 --lanes 16 --pes 1
```

The sweep snapshots sources, writes a manifest and retains logs/reports.
Its CSV PEs=1 denotes row pipelines; block64 has two dot units. Every weight
loader, scale loader, tile assembler, compute and SwiGLU loop must report II=1,
and all checked periods must meet the target. Missing reports fail closed.
A passing HLS estimate is not routed timing closure or measured utilization.

Recheck reports without synthesis:

```bash
python3 -u soc/hw/gemm/sweep_q4.py --block64 --recheck RESULTS_DIRECTORY --lanes 16 --pes 1
```

After inspecting synthesis, run RTL co-simulation at a passing target (example
250 MHz); this does not invoke Vivado implementation:

```bash
env SOC_GEMM_BLOCK64=1 SOC_GEMM_WEIGHT_BITS=4 SOC_GEMM_LANES=16 SOC_GEMM_PES=1 \
    SOC_GEMM_HW_MHZ=250 SOC_GEMM_HW_STAGE=cosim \
    vitis_hls -f soc/hw/gemm/build_hls.tcl
```

Inspect read burst lengths, independent HP0/HP1 activity, scale arbitration,
producer/consumer stalls, and total latency. The script currently requires
passing synthesis before co-simulation/export. No board commands are needed yet.

## Early CPU prefetch is a separate protocol change

This implementation overlaps chunks only after the normal START command.
It does not read DDR before START or after DONE/IDLE, and does not prefetch a
future job. A future PREFETCH descriptor can supply stable weight addresses
and shape while CPU prepares activations. EXECUTE must later identify that
same descriptor and provide ready activations. We must retain/pin allocations,
track buffer tags and readiness, and handle cancellation/replacement.
A next-matrix descriptor queue could extend this across job completion;
the FPGA cannot infer the next GGML operation from the current registers.

Reference for ownership semantics:
https://docs.amd.com/r/2022.2-English/ug1399-vitis-hls/Specifying-Arrays-as-Stream-of-Blocks

## Vitis 2022.2 RTL-generation crash workaround

The first 300 MHz run terminated with signal 11 during RTL generation for
`block64_compute_slots`, immediately after automatic FRP selection reported
control fanout 7696. This establishes a compiler crash, not a failed timing
check or a C-simulation deadlock. The stack trace is still needed to establish
the underlying compiler fault.

The compute loop now explicitly requests `style=stp` while retaining `II=1`.
This is a targeted workaround to test, not a verified fix. It leaves arithmetic,
tile ownership and HP routing unchanged. STP can increase control-fanout timing
pressure, so synthesis timing and RTL co-simulation remain required. First retry
only 300 MHz and preserve the original `hs_err_pid838540.log` and synthesis log.

## Accumulation scheduling revision

The STP retry synthesized with compute II=2 and 4.37 ns. Its scheduler reported
an accumulator carried dependency (`p_out15`) and two serial fadd operations
on the critical path. It did not report a tile-port scheduling violation in
that compute loop. Activation loading separately reported II=34.

The revised compute task emits two scaled terms plus first/last/valid metadata
for EVERY slot, including inactive tails. A separate DATAFLOW task owns 16
indexed accumulator registers; slot s accesses context s modulo 16. The true
RAW dependency distance is therefore 16, explicitly declared to HLS. This is
not a false-dependency override. Both FP additions request fulldsp latency=5,
using the original `(prev + term0) + term1` order; an odd final block bypasses
the second result. The compute task has no accumulator feedback.

The new term FIFO adds storage. Resource usage, achieved II and timing must be
remeasured. The CSV achieved_II and compute_ns fields now report the maximum
of dot-stage and accumulator-stage results. Both must pass, along with the
existing assembler, loaders and SwiGLU checks. Old reports without the new
accumulator module require their original checker, retained in the sweep snapshot.

The revised host tests pass; no Vitis result is available yet for this revision.

Block64 also inlines the existing half-to-float helper so the two dot units do
not rely on a single shared conversion module accepting two calls per cycle.
The conversion arithmetic itself is unchanged.

## Preserve accumulator memory dependencies

The next report showed dot generation at II=1 / 3.320 ns, but accumulation at
II=10 / 11.858 ns. The accumulator report retained all sixteen 32-bit registers,
with conditional update muxes and a distance-1 dependence on the transformed
`result.pe.value` state. It bound the two additions to one shared fadd instance.
This does not establish that resource sharing alone caused II=10; sharing can
also follow from the slower schedule.

The new candidate replaces complete partitioning with a 16 x 32-bit RAM_2P
LUTRAM, latency 1. The true RAW distance remains 16: one context is read and
updated per packet, with every context revisited after sixteen packets. No
false-dependence override is used. The forced fulldsp/latency-5 bindings have
been removed so scheduling can select the adder implementations and latencies.
Arithmetic order, context count, dot generation, DDR layout and HP mapping are
unchanged. Host tests cannot validate memory scheduling directives; inspect
synthesis and run RTL co-simulation before treating this as a hardware fix.

## Current candidate: pair first, then accumulate

The dual-port-memory retry produced dot II=1 and accumulator II=2. HLS now
reported the correct distance-16 RAW dependency, but the sequential two-add
feedback path could not satisfy it (accumulator pipeline depth 30).

With the user's approval to change rounding, compute now emits one pair sum
per slot. The accumulator performs only `prev + pair_sum`. A lone final block
bypasses the pair addition. There are still 16 accumulator contexts; weight
layout, scale handling, HP mapping and tile buffers are unchanged. The term
FIFO now carries one float rather than two. No adder latency is forced.

Host tests check ordinary results bitwise against an independently computed
pair-first reference. They compare pair-first and original sequential sums
using twice the standard gamma_n bound on the sum of absolute rounded terms.
Fused reference differences must also satisfy the existing SwiGLU absolute/
relative tolerance. These synthetic tests are not model-level quality validation.
The PAIR_ROUNDING line reports absolute and scaled differences. HLS synthesis
and RTL co-simulation remain required; no II=1 or timing claim is made yet.
