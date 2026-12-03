# Profiling the Q4 250 MHz SwiGLU overlay

This source branch combines the existing FPGA dispatch trace, LFM2 graph-stage
timing, XRT phase timing, and estimated payload bandwidth for each AXI port.
The bandwidth logger separates ordinary GEMV/GEMM from fused SwiGLU jobs.
The fused job's physical row count includes both gate and up weights; the
output port receives half as many rows. The estimate assumes the 16-context
Q4 overlay and includes no AXI handshake counters (`axi_counters=0`).

Build `llama-cli` and `llama-server` on Mario with the Ultra96 toolchain:

```sh
/usr/bin/cmake -S . -B build-swiglu-profile \
  -DCMAKE_TOOLCHAIN_FILE=/home/projects/gerstl/ece382m/ultra96_toolchain.cmake \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_SOC_GEMV=ON -DGGML_SOC_GEMV_FPGA=ON -DGGML_SOC_GEMV_XRT=ON \
  -DGGML_CPU_REPACK=OFF -DGGML_SOC_GEMM_WEIGHT_BITS=4
/usr/bin/cmake --build build-swiglu-profile --target llama-cli llama-server -j8
```

The profiler changes only software; reuse the validated matching F250 bit/HWH.

On the board, run with `SOC_SWIGLU=1`, `SOC_GEMV=1`,
`SOC_GEMV_BACKEND=fpga`, `SOC_GEMV_STRICT=1`, `SOC_GEMV_VERIFY=0`,
`SOC_GEMV_STATS=1`, `SOC_GEMV_PROFILE=1`, `SOC_GEMV_BANDWIDTH=1`, and
`SOC_LLM_PROFILE=1`. Set `SOC_LLM_PROFILE_PATH` to save the graph-stage
profile separately from the CLI log. Set `SOC_LLM_PROFILE_NODES=1` for every
GGML node. Set `SOC_GEMV_TRACE=1` for per-job dispatch and hardware events.

For throughput comparisons, run the same binary with `SOC_GEMV_TRACE=0`,
`SOC_LLM_PROFILE=0`, and `SOC_LLM_PROFILE_NODES=0`. Keep XRT phase and
bandwidth summaries enabled if those are the measurements under comparison.
The detailed trace and node timing add CPU overhead.

`PORT_BANDWIDTH` reports modeled payload bytes divided by host start-to-done
time, not measured AXI utilization. `fpga_host_ms` includes submission, DMA
synchronization, and wait time, not just fabric execution. The merged XRT
backend maps the control registers through `/dev/mem` at `0xA0000000`; run as
root and use the lock at `/run/soc-gemv-a0000000.lock`.
