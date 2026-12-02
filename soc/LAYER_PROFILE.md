# LFM2 layer timing profile

The existing `[soc-fpga]` trace reports the GGML matmul hook, CPU rejection,
FPGA initialization, submission and completion. Layer timing is separate and
disabled by default. It uses the same CPU graph that calls the FPGA backend.

Run the cross-compiled `llama-cli` or `llama-server` with:

```sh
SOC_LLM_PROFILE=1 \
SOC_LLM_PROFILE_PATH=/tmp/lfm-layer-profile.log \
SOC_GEMV_TRACE=0 \
SOC_GEMV_BANDWIDTH=0 \
./llama-cli -m /lab1/LFM2-350M-Q4_0.gguf -t 1 -tb 1 -c 512 -b 512 -ub 8 \
  --single-turn -p 'Explain hardware acceleration.' -n 16
```

For individual GGML nodes, add `SOC_LLM_PROFILE_NODES=1`. Keep
`SOC_GEMV_TRACE=1` when the existing dispatch/debug events are also needed.
The profiler writes and flushes one `STAGE` line per named stage and one
`GRAPH` line per graph. `phase=decode` means one input token; all other
microbatches are `phase=prefill`. Layer `-1` covers embedding and output.

Summarize a long run on the host:

```sh
python3 soc/tools/summarize_layer_profile.py /tmp/lfm-layer-profile.log
python3 soc/tools/summarize_layer_profile.py /tmp/lfm-layer-profile.log --phase decode
```

Stages follow LFM2 graph callback markers: operator normalization,
short convolution or attention projections, FFN normalization, up/gate,
activation, down projection, layer output, output normalization and final
projection. Stage time includes graph operations since the prior marker;
`fpga_host_ms` is wall time of nodes that successfully submitted to the
FPGA, including host preparation, DMA synchronization and waiting. It is
not raw fabric execution time or AXI active bandwidth. `cpu_host_ms` is
the remainder of the measured node time. Graph `wall_ms` also includes
time outside measured nodes. Profiling adds overhead; use the normal
benchmark with `SOC_LLM_PROFILE=0` for throughput comparisons.
