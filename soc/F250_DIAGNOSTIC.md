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

The next stage will add board cycle and AXI monitors to this isolated branch.
Do not infer the source of stalls from co-simulation alone. The board test
must compare `M=1024, nb=144, N=1` with `M=1024, nb=32, N=1` and report both
per-job cycles and HP0/HP1/HP2 activity. A counter inside an HLS blocking
read or write loop would miss cycles while that loop is stopped; board stall
counts need independent RTL handshake monitoring.
