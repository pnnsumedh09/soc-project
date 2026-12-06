#!/usr/bin/env bash
# Run on Mario after loading Xilinx 2022.2. Keep the closed baseline untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
unset SOC_GEMM_PS_CONFIG
export SOC_GEMM_BOARD_PART=avnet.com:ultra96v2:part0:1.2
export SOC_GEMM_BOARD_REPO="${SOC_GEMM_BOARD_REPO:-/misc/scratch/$USER/project/XilinxBoardStore/boards/Avnet}"
export SOC_GEMM_JOBS="${SOC_GEMM_JOBS:-8}"
test -d "$SOC_GEMM_BOARD_REPO" || { echo "Missing board repo $SOC_GEMM_BOARD_REPO"; exit 1; }
python3 -u soc/hw/gemm/sweep_q4.py --mhz 250 --lanes 16 --implement

# Cross-compile in a subshell without the Xilinx-shipped shared libraries.
(
    unset LD_LIBRARY_PATH
    /usr/bin/cmake -S . -B build-compute-order \
        -DCMAKE_TOOLCHAIN_FILE=/home/projects/gerstl/ece382m/ultra96_toolchain.cmake \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
        -DGGML_SOC_GEMV=ON -DGGML_SOC_GEMV_FPGA=ON -DGGML_SOC_GEMV_XRT=ON \
        -DGGML_CPU_REPACK=OFF -DGGML_SOC_GEMM_WEIGHT_BITS=4 \
        -DGGML_SOC_GEMM_COMPUTE_ORDER=ON
    /usr/bin/cmake --build build-compute-order --target llama-cli llama-server -j"$SOC_GEMM_JOBS"
)
test -x build-compute-order/bin/llama-cli && test -x build-compute-order/bin/llama-server || exit 1
echo "SOFTWARE READY in $PWD/build-compute-order/bin"
