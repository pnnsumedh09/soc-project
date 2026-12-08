# LFM2.5 with CPU matrix multiplies and FPGA attention

The hardware baseline is `gemm-q4-f250-attention-engine` at `a2c00414f`. It uses the 250 MHz combined overlay with 64-beat Q4 weight and scale read limits. The board installation is `/soc_final/gemm_board/q4-f250-attention-engine.BY7btk/`.

This branch changes software only. `SOC_GEMV=0` sends GEMV, GEMM, and SwiGLU through the CPU path. `SOC_ATTN_FPGA=1` still initializes the shared XRT adapter and runs eligible decode attention on the FPGA. The GEMV IP remains in the overlay but receives no jobs. This is sufficient to measure total inference time without FPGA matrix multiplies; physically removing the idle IP would require a new bitstream.

The model is `LFM2.5-350M-QAD-Q4_0-output-q4.gguf`, SHA-256 `7072a8b7dcd0f8b7e5cc36f501971766c426cf2b774f370a357abfa523a2544d`. Its metadata reports 16 layers, 1,024 embedding width, 4,608 FFN width, 16 attention heads and eight KV heads on attention layers. Store it at `/soc_final/gemm_board/models/LFM2.5-350M-QAD-Q4_0-output-q4.gguf` on the board.

Build the ARM software package on Mario with `bash soc/build_attn_cpu_gemm.sh`. It writes `attn-cpu-gemm-lfm25-software.tar.gz` and its SHA-256 file in the worktree. Install the package separately from the model and run `run_lfm25_attention_cpu_gemm.sh` as root. The runner checks the model hash, loads the 64-beat overlay, verifies FPGA attention, confirms GEMM is disabled, and runs `/lab1/llama-bench/benchmark.py` with one 300 MHz CPU core. It prints elapsed wall time and saves the benchmark log and JSON result.
