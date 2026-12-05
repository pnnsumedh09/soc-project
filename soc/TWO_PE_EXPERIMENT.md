# Q4 SwiGLU two-PE experiment

This branch starts from `gemm-q4-swiglu-250mhz-profile` at `f4a23ecf2efb595ebab4d5204da5b8a7e596a38e`, which contains the F250 SwiGLU design from `959f62778`. It adds a selectable second processing element and counter changes for a higher-frequency HLS sweep.

## Architecture

A PE is one 32-element Q4/Q8 dot-product pipeline, scale multiplication, and FP32 accumulation pipeline. `SOC_GEMM_LANES=16` gives each PE 16 accumulator contexts. `SOC_GEMM_PES=2` creates two copies of that arithmetic using the unrolled `shared_compute_pes` loop and separately partitioned accumulator state.

Both PEs use the same activation block in a slot, with different weight rows. Every output retains the original block accumulation order; no output is formed by combining partial sums from different PEs.

For GEMV (`N=1`), a group covers 32 rows:

| Slot within block | PE 0 row | PE 1 row |
| --- | --- | --- |
| 0 | 0 | 1 |
| 1 | 2 | 3 |
| 2 | 4 | 5 |
| 15 | 30 | 31 |

The next block revisits those same rows after 16 slots. Once all blocks are accumulated, the next group handles rows 32 through 63. The row formula is `group * 32 + lane * 2 + pe`. Each PE has its own accumulator rotation and weight/scale FIFO inputs. Tail rows are masked.

For GEMM (`N>1`), PE 0 handles row `2 * group` and PE 1 handles row `2 * group + 1`. Each holds its own weight block while both rotate over the same 16 activation columns. This preserves the original weight reuse across columns. With N=8, the last eight slots remain inactive in both PEs, as in the original schedule. Additional column tiles reload weights using the existing scheme.

The activation store, AXI interfaces, register map, input weight layout and host dispatch API are shared. There are 32 weight-row FIFO contexts and 32 FP32 accumulator contexts in the two-PE configuration. The existing output interface serializes ordinary paired results.

Fused jobs already interleave gate/up weight rows. PE 0 computes gate and PE 1 computes up for the same channel, so a pair arrives together. One shared SwiGLU stage computes `SiLU(gate) * up`. Ordinary matmuls use the same two PEs and bypass that operation.

The weight loader still supplies one 128-bit Q4 block per cycle. Two arithmetic pipelines therefore do not establish twice the sustained decode throughput. Prefill can reuse weights across columns. No two-PE board throughput measurement is available yet.

## Counter timing change

The initial higher-frequency sweep reported a 3.853 ns path in both weight loaders through `block_in_row`: increment, select, compare, select, register. The compute report also identified a `lane + 1` comparison on a feedback path.

The current source compares the old block counter against a precomputed `nb - 1`, then resets or increments it. It compares the old lane against `N_TILE - 1`. Block and lane counters are unsigned eight-bit values, with a compile-time range guard. The supported maximum is 152 blocks and 32 row contexts. Global row/group and transfer counters remain 32-bit.

The report checker now requires compute, SwiGLU, weight loading and scale loading to achieve II=1, with their estimated periods within the requested clock target. The CSV exposes both loader IIs and periods.

## Synthesis on Mario

From this branch's checkout, with Vitis HLS 2022.2 loaded:

```sh
python3 -u soc/hw/gemm/sweep_q4.py --mhz 275 300 325 350 --lanes 16 --pes 2
```

This is synthesis only. Each invocation creates a fresh `pe-sweep-*` directory with source snapshots, hashes, logs and `sweep.csv`. It continues across rejected targets and exits nonzero if any target fails. HLS timing is an estimate; routed timing is a separate requirement.

To re-evaluate saved reports after a checker update, use the current checkout's script:

```sh
python3 -u soc/hw/gemm/sweep_q4.py --recheck pe-sweep-zoljajcq
```

This requires no Xilinx tools and writes `sweep_rechecked.csv`, preserving the original CSV, logs and source snapshots. `REPORT_PASS` means the saved II/timing reports meet the checks; it does not claim a new simulation, synthesis run or implementation. The parser accepts exact loop names and flattened names such as `load_shared_quant_tiles_load_shared_quant_blocks`, while rejecting ambiguous matches.

Use `--pes 2` explicitly: the default remains one PE. The existing `soc/build_swiglu_250.sh` is the original one-PE build entry point.

Once a 250 or 300 MHz target is selected, the existing implementation flow can run RTL co-simulation, IP export and Vivado routing:

```sh
export SOC_GEMM_BOARD_PART=avnet.com:ultra96v2:part0:1.2
export SOC_GEMM_BOARD_REPO=/misc/scratch/$USER/project/XilinxBoardStore/boards/Avnet
unset SOC_GEMM_PS_CONFIG
python3 -u soc/hw/gemm/sweep_q4.py --mhz 300 --lanes 16 --pes 2 --implement
```

Adjust the board repository to its installed location. Implementation currently accepts only 250/300 MHz; other clock targets require a separate PS/PL clock configuration change. Two-PE artifact tags end in `_pe2`.

## Evidence and deployment status

Before the counter change, the user ran the original one-PE source and the two-PE source at 250 MHz on Mario:

| HLS estimate | Original 1 PE | 2 PEs before counter change |
| --- | --- | --- |
| Compute II | 1 | 1 |
| SwiGLU II | 1 | 1 |
| Top period, ns | 3.853 | 3.853 |
| Compute period, ns | 3.570 | 3.776 |
| BRAM18 | 204 | 360 |
| DSP | 49 | 77 |
| FF | 29,212 | 42,683 |
| LUT | 19,748 | 26,394 |

The subsequent 275/300/325/350 MHz sweep retained compute/SwiGLU II=1 but failed timing acceptance, with the loaders at 3.853 ns. These results precede the counter fix; the current revision still needs its HLS sweep.

Host numerical tests pass for Q4 with one/two PEs and 8/16 contexts, plus the Q8 one-PE regression. Tests include partial tiles, odd row counts, maximum K, fused jobs and invalid scales, with address/undefined-behavior sanitizers. Ordinary results use bitwise reference comparisons; fused results use the existing SwiGLU tolerance. Synthetic report tests check rejection of slow or II>1 loaders. Host tests do not establish RTL FIFO behavior or routed timing.

This is a source experiment. Inherited `deploy/` files are the earlier F150 artifacts, not two-PE artifacts. Matching bit/HWH and ARM CLI/server files must be built and validated before replacing them or running a board benchmark. No two-PE RTL co-simulation, routed implementation or board result has been reported yet.
