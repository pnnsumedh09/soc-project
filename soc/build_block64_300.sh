#!/usr/bin/env bash
# Run on Mario with Xilinx 2022.2 loaded. Build matching hardware and software.
set -euo pipefail
cd "$(dirname "$0")/.."
unset SOC_GEMM_PS_CONFIG
export SOC_GEMM_BOARD_PART=avnet.com:ultra96v2:part0:1.2
export SOC_GEMM_BOARD_REPO="${SOC_GEMM_BOARD_REPO:-/misc/scratch/$USER/project/XilinxBoardStore/boards/Avnet}"
export SOC_GEMM_JOBS="${SOC_GEMM_JOBS:-8}"
export SOC_GEMM_BLOCK64=1 SOC_GEMM_WEIGHT_BITS=4 SOC_GEMM_LANES=16 SOC_GEMM_PES=1
export SOC_GEMM_HW_MHZ=300 SOC_GEMM_HW_BURST=64 SOC_GEMM_HW_OUTSTANDING=8
export SOC_GEMM_HW_PART=xczu3eg-sbva484-1-i SOC_GEMM_CONTROL_BASE=0xA0000000
export SOC_GEMM_HW_STAGE=export SOC_GEMM_BUILD_STAGE=bitstream
for tool in vitis_hls vivado; do command -v "$tool" >/dev/null; done
test -d "$SOC_GEMM_BOARD_REPO" || { echo "Missing board repo: $SOC_GEMM_BOARD_REPO"; exit 1; }
toolchain=/home/projects/gerstl/ece382m/ultra96_toolchain.cmake
test -f "$toolchain" || { echo "Missing toolchain: $toolchain"; exit 1; }
mkdir -p build-block64-contig/logs
(
    unset LD_LIBRARY_PATH
    /usr/bin/cmake -S . -B build-block64-contig \
        -DCMAKE_TOOLCHAIN_FILE="$toolchain" \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
        -DGGML_SOC_GEMV=ON -DGGML_SOC_GEMV_FPGA=ON -DGGML_SOC_GEMV_XRT=ON \
        -DGGML_CPU_REPACK=OFF -DGGML_SOC_GEMM_WEIGHT_BITS=4 \
        -DGGML_SOC_GEMM_BLOCK64=ON
    /usr/bin/cmake --build build-block64-contig --target llama-cli llama-server -j"$SOC_GEMM_JOBS"
) 2>&1 | tee build-block64-contig/logs/software.log
test -x build-block64-contig/bin/llama-cli
test -x build-block64-contig/bin/llama-server

# The existing export stage repeats C simulation, synthesis and RTL co-simulation.
vitis_hls -f soc/hw/gemm/build_hls.tcl 2>&1 | tee build-block64-contig/logs/export.log
grep -q 'Q4_0 GEMM HLS stage export completed:' build-block64-contig/logs/export.log
if grep -qE '^[[:space:]]*ERROR:' build-block64-contig/logs/export.log; then exit 1; fi

vivado -mode batch -source soc/hw/vivado/gemm/build_vivado.tcl \
    2>&1 | tee build-block64-contig/logs/vivado.log
grep -q 'GEMM bitstream/HWH/XSA:' build-block64-contig/logs/vivado.log
if grep -qE '^[[:space:]]*ERROR:' build-block64-contig/logs/vivado.log; then exit 1; fi
stem=soc/hw/out/gemm_q4_f300_b64_o8_l16_sg_block64_dualhp_contig
for ext in bit hwh xsa; do test -s "$stem.$ext"; done
printf 'HARDWARE READY: %s.{bit,hwh,xsa}\n' "$PWD/$stem"
printf 'SOFTWARE READY: %s/build-block64-contig/bin/{llama-cli,llama-server}\n' "$PWD"
printf 'REPORTS: %s/soc/hw/vivado/gemm_q4_f300_b64_o8_l16_sg_block64_dualhp_contig/\n' "$PWD"
