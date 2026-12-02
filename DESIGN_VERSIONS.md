# FPGA Design Versions

Use immutable tags for grading and reproduction. Development branches may
continue changing after a design has been validated.

## Validated designs

| Design | Development branch | Validated tag | Status |
|---|---|---|---|
| Golden Q8_0 GEMV | `gemv-golden` | `ultra96-q8-gemv-golden-v1` | Validated |
| Q8_0 GEMM/GEMV, N≤8 | `gemm-compiletime-quant` | `ultra96-q8-gemm-n8-validated-v1` | Ultra96-V2 validated |
| Q4_0 GEMM/GEMV, grouped 100 MHz | `gemm-compiletime-quant` | Not tagged | Ultra96-V2 correctness validated; submitted design |

## Development checkpoints

### Q4_0 flattened shared engine, 250 MHz experiment

- Branch: `gemm-q4-f250-ii1`.
- Software base: `d911d201c`, retaining the LFM submission's UIO discovery and stdout diagnostics.
- Hardware candidate: restored from `6ee7b6dac` on `gemm-q4-clock-experiments`.
- Keeps one shared compute engine and the rotating eight-context accumulator.
  Uses shorter loader counters and a separately pipelined exact block-sum conversion.
- Target: 250 MHz with compute II=1. First HLS result: II=2, estimated Fmax
  280.11 MHz (`f234f9003`). Feedback-bypass revision awaits HLS; RTL, routed
  timing and board validation are pending. Deployment artifacts remain F150.
- Build and validation sequence: [F250_EXPERIMENT.md](soc/hw/gemm/F250_EXPERIMENT.md).

### Q4_0 split-datapath area baseline

- Branch: `gemm-compiletime-quant`
- Tag: `q4-split-datapath-area-baseline-v1`
- Commit: `162a346c698915cc0dbd68e32c2b1a4b4f52f495`
- Status: non-final measurement baseline; do not use as the area-constrained design.
- Functionality: N=1 uses an eight-row-interleaved DATAFLOW network; N>1
  uses the existing eight-column-reuse DATAFLOW network.
- Q4_0 C simulation and RTL co-simulation passed. The main N=1 compute loop,
  `compute_decode_block_rows`, achieved target II=1 and final II=1.
- The 100 MHz implementation met timing with setup WNS 4.874 ns and hold
  WHS 0.010 ns.
- HLS estimated the N=1 network at 81 BRAM18 and 28 DSP, the N>1 network at
  100 BRAM18 and 35 DSP, and the complete top at 181 BRAM18 and 63 DSP.
  The exact summation confirms that the arithmetic and buffering were not
  shared between the two runtime-selected networks.
- Vivado implementation used 73 Block RAM tiles and 89 DSPs.
- N=1 FIFO depth is 304 entries (two maximum-width rows); N>1 FIFO depth is
  2432 entries (sixteen maximum-width rows).
- Successor: replace both DATAFLOW networks with one shared dot-product,
  accumulator, FIFO, activation-storage, and output datapath. Interpret the
  eight contexts as rows for N=1 and columns for N>1.

### Q4_0 shared-engine hardware candidate

- Branch: `gemm-compiletime-quant`
- Commit: `fe250ce7fb844cd5057abbf12c6458e84e376485`
- Status: submitted, board-validated grouped 100 MHz design. This commit is the
  pre-flattening hardware source; the later documentation commit is not needed to build it.
- Architecture: one shared FIFO set, activation store, 32-element dot-product
  pipeline, and eight-context accumulator bank. Contexts represent rows for
  N=1 and columns for N>1.
- The shared FIFOs use depth 152, equal to one maximum-width row per lane.
- Q4_0 C simulation and RTL co-simulation passed, including N=1 and N>1 test
  shapes. The `shared_compute_slots` loop achieved target II=1 and final II=1.
- HLS top estimate: 144 BRAM18, 36 DSP, 13,383 FF, and 15,215 LUT.
- The 100 MHz Ultra96-V2 implementation met timing with setup WNS 4.088 ns,
  TNS 0, hold WHS 0.010 ns, and THS 0.
- Vivado implementation used 51.5 Block RAM tiles, 49 DSPs, 9,679 CLB LUTs,
  and 11,944 CLB registers.
- Relative to the split-datapath implementation, this reduces implemented
  Block RAM tiles by 29.5% and DSPs by 44.9%.
- Ultra96-V2 Q4_0 model test: forced GEMV completed 7,101 N=1 offloads;
  the N≤8 test completed 1,161 offloads (171 N=1, 990 N>1, max N=8).
  Both had zero CPU fallbacks and zero stale repacks. The maximum relative
  FPGA/CPU verification error was 1.09e-6 and 1.08e-6 respectively.
- The persistent FPGA cache held 168 matrices using 201.6 MB.

### Q4_0 flattened shared engine, 150 MHz hardware candidate

- Branch: `gemm-q4-flatten-f150`
- Hardware source commit: `102f3eeb6905c5810926258cdfeccb59974ae8ed`
- Status: C simulation, HLS synthesis, RTL co-simulation, and Vivado
  implementation passed. Board correctness and performance are pending.
- One compute pipeline spans all row groups in each activation tile. Final
  results enter an output stream consumed by a concurrent AXI writer.
- At N≤8, there is one compute-pipeline run for the entire accelerator job.
  Both `shared_compute_slots` and `write_shared_output_packets` have final II=1.
- The 150 MHz implementation uses PL0 period 6.666 ns and meets timing:
  setup WNS 1.027 ns, TNS 0; hold WHS 0.010 ns, THS 0.
- The 100 MHz flattened implementation also passed timing and used 51.5
  Block RAM tiles, 48 DSPs, 9,798 CLB LUTs, and 12,119 CLB registers.

## Development branch index

| Branch | Purpose | Validation status |
|---|---|---|
| `soc-gemv-accel` | Default integration branch and design documentation | Active |
| `gemv-golden` | Stable golden GEMV design | Validated |
| `gemm-compiletime-quant` | Compile-time Q8_0/Q4_0 GEMM development | Q8_0 and grouped Q4_0 board validated |
| `gemm-q4-flatten-f150` | Flattened Q4_0 shared engine at 150 MHz | HLS/RTL and Vivado passed; board validation pending |
| `gemv-q4-0` | Q4_0 GEMV development | Needs status documentation |
| `gemv-q4` | Earlier Q4 development | Needs status documentation |
| `gemv-activation-quant` | Activation-quantization development | Experimental |
| `combination-a-feasible` | Earlier design exploration | Historical |
| `qemu-gemv-ng` | QEMU/GEMV development | Historical |

## Golden Q8_0 GEMV

- Branch: `gemv-golden`
- Tag: `ultra96-q8-gemv-golden-v1`
- Purpose: stable single-column FPGA GEMV implementation.

To reproduce:

```bash
git fetch origin --tags
git checkout ultra96-q8-gemv-golden-v1

```

## Q8_0 GEMM/GEMV

- Branch: `gemm-compiletime-quant`
- Tag: `ultra96-q8-gemm-n8-validated-v1`
- Commit: `e84dc04a305a3c9e3dbe9123520ab1638914a45b`
- Supports `N=1` GEMV and `N<=8` GEMM.
- Uses eight-column weight reuse, DATAFLOW prefetch, four HP ports, and a
  persistent FPGA weight cache.

To reproduce:

```bash
git fetch origin --tags
git checkout ultra96-q8-gemm-n8-validated-v1
```
