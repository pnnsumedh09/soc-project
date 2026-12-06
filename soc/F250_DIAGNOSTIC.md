# F250 FFN-down diagnosis

This branch starts from F250 profile commit `f4a23ecf2`. Q4 weight and scale
FIFO depths remain 152. The kernel, AXI mapping, weight layout, and host ABI
are unchanged in this first diagnostic stage.

## RTL co-simulation on Mario

Run from this branch's own checkout with Xilinx 2022.2 on PATH:

```bash
set -o pipefail
SOC_GEMM_DIAGNOSTIC=1 \
SOC_GEMM_HW_STAGE=cosim \
SOC_GEMM_WEIGHT_BITS=4 \
SOC_GEMM_LANES=16 \
SOC_GEMM_HW_MHZ=250 \
SOC_GEMM_HW_BURST=64 \
SOC_GEMM_HW_OUTSTANDING=8 \
vitis_hls -f soc/hw/gemm/build_hls.tcl 2>&1 | tee f250-diagnostic-cosim.log
```

The diagnostic testbench calls the kernel twice: `M=32, nb=32, N=1` and
`M=32, nb=144, N=1`. Thirty-two rows cross one 16-row group boundary. The
scale pointer's co-simulation depth is 4608 for the longer shape. The Q4
quant and scale FIFOs are still 152 entries. The diagnostic co-simulation
enables channel profiling and full RTL trace; it does not resize FIFOs.

Inspect `soc/hw/hls_work/gemm/q4_f250_b64_o8_l16_sg/solution/sim/report/`
and the dataflow viewer for process read-block, write-block, and channel
occupancy. Keep the two transactions separate when reading the timeline.
Co-simulation models memory differently from board DDR and cannot establish
HP-port behavior on the board.

Mario's two-call co-simulation passed. In the 144-block transaction, the lane-0
weight FIFO reached 152 entries. The weight and scale loaders had 5,576 and
5,575 write-blocked cycles, respectively, while compute had 1,861 input-blocked
cycles. The 32-block transaction had none of those stalls. The 144-block RTL
latency was 12,684 cycles for 32 rows; the 32-block latency was 2,780 cycles.
The weight and scale stall counts overlap and must not be added. These are
co-simulation counts, not board DDR timings.

## Board counter build

`SOC_GEMM_DIAGNOSTIC=1 bash soc/build_swiglu_250.sh` builds in a fresh sweep
directory. HLS co-simulation still checks the original C design and FIFO
depths. After HLS IP export, `patch_f250_diag_rtl.py` adds observational
counters to the exported Verilog, then Vivado routes that patched IP. The
patcher checks the generated module structure and fails if it differs from
the Vitis 2022.2 RTL captured here. The instrumentation is not covered by the
HLS co-simulation; routed timing and board readout are required checks.

The control interface gains a selector at 0x70 and read-only counter data at
0x74. Selector 0 returns the `F2D2` signature. The remaining selectors return:

| Select | Counter |
| ---: | --- |
| 1 | Total kernel cycles, start through done |
| 2, 3 | Weight and scale loader cycles with a FIFO write requested while full |
| 4, 5 | Compute cycles with a weight or scale FIFO read requested while empty |
| 6 | Compute output FIFO write blocked by full FIFO |
| 7 | Accepted weight FIFO reads, one per compute slot in N=1 |
| 8–10 | Weight AXI AR wait cycles, accepted R beats, R gap cycles |
| 11–13 | Scale AXI AR wait cycles, accepted R beats, R gap cycles |
| 14–16 | Activation AXI AR wait cycles, accepted R beats, R gap cycles |
| 17, 18 | Cumulative activation-load and compute-loop active cycles |

For each AXI reader, a *gap* means that it has accepted a read address with
unreturned beats and RVALID is low. These taps are at the HLS master
interfaces, before the Vivado interconnect; they indicate read response gaps
seen by the kernel, not physical HP port counters. The FIFO counters observe
actual read/write attempts and full/empty flags, so they continue advancing
even when an HLS pipeline is blocked.

The matching ARM binary prints one `soc_gemv hw_diag` line per completed
`M=1024, N=1` job with `nb=32` or `144` when `SOC_GEMV_DIAG=1`. It reads the
counter registers after the timed kernel completion. It rejects a bitstream
without the `F2D2` signature. Compare repeated jobs of both shapes using the
same model, thread count, and logging settings; check the count of accepted
compute slots against `M*nb`. The counters should distinguish loader back
pressure, compute starvation, and read-response gaps on the board. A
performance difference by itself cannot identify which one dominates.

The first board counter build (`205556bf1`, `F2D1`) reset at `ap_ready`, which
the generated top asserts at completion. Its board log reported zero slots and
zero AXI beats, so those counter values are invalid. The corrected `F2D2`
build resets on `ap_CS_fsm_state1 && ap_start`, the start of a new top-level
transaction, and freezes at `ap_done`. The original board elapsed times are
still useful; they were measured independently by the host.
