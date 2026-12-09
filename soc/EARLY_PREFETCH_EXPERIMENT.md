# F250 first-tile prefetch experiment

Branch: `gemm-q4-f250-early-prefetch`, based on board-validated
`gemm-q4-f250-gemvonly-attn-lfm25` at `86dd88821dd019c7b9a649b6415246a86ad94454`.
The validated overlay and its benchmark results stay in the original worktree
and board directory. The larger-model branch `gemm-q4-f250-lfm25-12b` is not
the base of this experiment.

The graph runner looks ahead to the next eligible decode Q4 matrix or fused
gate/up pair. The existing cache supplies the same compute-order packed weight
and scale device addresses used by the eventual job. When
`SOC_GEMV_EARLY_PREFETCH=1`, the HAL starts a short activation-free HLS
transaction that fills a persistent 16-row tile in BRAM. A later compute
transaction uses that tile only if the weight/scale addresses, row count,
block count, and compute-order layout match. Otherwise the original DDR loader
runs. The top-level HLS start/done protocol serializes fill and compute.
`SOC_GEMV_EARLY_PREFETCH=0` uses the same new binary and overlay but sends no
prefetch commands.

The first tile has at most 16 x 152 Q4 blocks, about 44 KiB including scales.
The rest of each matrix streams normally. Prefetch can overlap preceding CPU
work or the separate FPGA attention IP. It cannot overlap another job on the
same GEMV IP. It adds an extra command per prefetched job, so net speedup is
not assumed.

## Validation gates

1. Run `bash soc/tests/run_compute_order.sh` on Mac or Mario. This includes
   bitwise output comparison for prefetched use and identity miss, plus HAL
   prefetch/busy tests. Compile the GEMV-only host test as in the handoff.
2. On Mario, run `bash soc/build_early_prefetch.sh ATTENTION_IP_DIR` after
   sourcing Xilinx 2022.2. It runs HLS C simulation, synthesis, RTL co-sim,
   checks GEMV/SwiGLU and prefetch loader II=1, checks the exported register
   offsets, then routes and rejects negative setup WNS. It builds ARM CLI,
   server, and the attention numerical test, and produces a SHA-256 package.
3. Install the package in its own board directory. Run
   `bash run_prefetch_ab.sh` as root there after loading the PYNQ Python
   environment. It checks board clocks, loads this overlay, and runs the same
   binary/model/prompt off/on/on/off. It saves per-shape job and prefetch CSVs.
   Add `--full` to run `benchmark.py` once per mode after the short tests.

The prefetch CSV reports CPU-observed fill duration and CPU-observed ready lead.
The actual hardware-ready instant may precede the observation; the lead is a
lower bound. Job `poll_wait` includes FPGA work and CPU polling, so these
measurements cannot by themselves split DDR stalls from dot-product cycles.

The model defaults to `LFM2-fast-4608.gguf`; set `SOC_BOARD_MODEL` to use the
validated LFM2.5-350M QAD model. Keep model, flags, clocks, and overlay identical
between the two modes.
