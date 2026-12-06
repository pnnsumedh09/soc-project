# F250 Q4 FIFO-depth experiment

Branch: `gemm-q4-swiglu-f250-fifo304` from profiling commit `f4a23ecf2`.
This is an isolated experiment; retain the existing F250 overlay and board files.

## Change and hypothesis

Only the Q4 quant (`q0_fifo`) and weight-scale (`scale_fifo`) streams change
from depth 152 to 304 per lane. The 16-context compute schedule, weight layout,
AXI port mapping, burst settings, 250 MHz target, host ABI, and software are
unchanged. Q8 stream depths remain 152.

For `N=1`, each loader reads rows in DDR order while compute rotates through
16 row contexts. A 144-block FFN-down row nearly fills the original 152-entry
stream for its lane. Depth 304 can hold two 152-block rows, allowing the loader
to start the next row group before compute empties the previous group's stream.
It might improve burst continuity or hide DDR latency. It cannot increase DDR
bandwidth, and larger FIFOs can consume more BRAM. No throughput gain is claimed
until measured on the board.

## Validation on Mario

Use a fresh checkout/worktree for this branch and Xilinx 2022.2. The sweep
snapshots source into a new results directory, so it cannot reuse F250 IP.
First synthesize and inspect II and estimates:

```bash
python3 -u soc/hw/gemm/sweep_q4.py --mhz 250 --lanes 16
```

If the result passes, run export/co-simulation and route in the same isolated
checkout:

```bash
unset SOC_GEMM_PS_CONFIG
export SOC_GEMM_BOARD_PART=avnet.com:ultra96v2:part0:1.2
export SOC_GEMM_BOARD_REPO=/misc/scratch/$USER/project/XilinxBoardStore/boards/Avnet
python3 -u soc/hw/gemm/sweep_q4.py --mhz 250 --lanes 16 --implement
```

Check the Verilog co-simulation result, implemented clock and positive setup/
hold slack. Record `soc/hw/vivado/gemm_q4_f250_b64_o8_l16_sg/utilization.rpt` and
`timing_summary.rpt` from the sweep's results directory. The existing F250
binary is ABI compatible; do not build or change software for this comparison.
Install the new `.bit` and `.hwh` under a separate board directory, then load
that overlay before running the same CLI and model as the F250 baseline.

Use the same CPU affinity, model, prompt, token count, `-t 1 -tb 1 -c 512 -b
512 -ub 8`, `SOC_SWIGLU=1`, and trace/profile settings for both variants.
Capture per-shape `start_to_done_ns`, particularly `M=1024, blocks=144` FFN
down and 32-block jobs. A selective reduction in the 144-block time supports
better next-row buffering; a full benchmark alone does not identify the cause.
No FIFO-empty or AXI stall counters are included, so this remains a controlled
hypothesis test rather than a direct stall measurement.
