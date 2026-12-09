# LFM2.5-1.2B FPGA adaptation

This branch is an experiment based on the validated F250 GEMV-only and attention design. It does not replace the submitted bitstream or model.

The Q4_0 model has K=8192 for FFN-down (256 blocks), 32 query heads, eight KV heads, and head dimension 64. GEMV now accepts up to 256 blocks. Its 16 weight and scale FIFOs remain 152 entries deep; each loader refills the FIFO while the compute loop drains it. The activation array holds the full 256-block vector. The attention kernel handles 32 query heads with four query heads per KV head and retains the 16-term KQ reduction and eight-wide value update. The attention signature changes so the software rejects an older attention IP.

The model has 93 dense Q4_0 matrices excluding embeddings. Their repacked quant and scale buffers need 627.75 MiB of DMA memory, rounded to 4 KiB allocations. With six attention layers, KV mirrors can add up to 48 MiB at 4096 physical rows, plus activation/output buffers and allocator overhead. The board's prior 640 MiB CMA reservation is too small for that worst case. Check `/proc/meminfo` and the board's total RAM before increasing CMA. Aim for at least 768 MiB CMA; 1 GiB gives more room if normal RAM remains sufficient for the model and server. No boot configuration has been changed on this branch.

Native host checks passed for 8192-wide Q4 GEMV, fused SwiGLU, attention numerical results, KV mirror reuse, and attention graph integration. Vitis HLS synthesis, II, timing, routed utilization, ARM software, board memory fit, and benchmark performance are not yet validated. On Mario, load Xilinx 2022.2 and run `bash soc/build_attention_engine.sh` from this branch. The script builds a GEMV-only IP and matching 32-head attention IP, checks synthesis and route, then packages bitstream, HWH, ARM binaries, and board runner. Do not use an older bitstream with this software.

The board runner expects `LFM2.5-1.2B-Instruct-Q4_0.gguf` in `/soc_final/gemm_board/models/` and its own package in `/soc_final/gemm_board/q4-f250-lfm25-12b/`. Run `run_lfm25_12b.sh quick` before `full` after verifying hashes and available memory.
