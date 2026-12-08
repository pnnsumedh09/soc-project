# F250 GEMV counter experiment

This branch adds read-only counters to the existing 250 MHz GEMV IP in the combined GEMV and attention overlay. It leaves the weight layout, compute schedule, and attention IP unchanged. Build with `SOC_GEMM_DIAGNOSTIC=1 bash soc/build_attention_engine.sh`; the build patches exported GEMV RTL before Vivado imports it. The patch requires Vitis 2022.2 RTL anchors and stops if they differ.

After a successful HLS export, set `SOC_ATTENTION_RESUME_BUILD` to that build directory and `SOC_GEMM_RESUME_EXPORT=1` to reuse both exported IPs when changing only the diagnostic patcher or HAL. This avoids another HLS run after a patcher failure.

The counter overlay returns signature `F2D3` at selector 0. With `SOC_GEMV_DIAG=1`, the HAL reads selectors 1-18 after a successful decode call and prints the first eight calls of each target shape: fused M=9216/nb=32, FFN down M=1024/nb=144, and output M=65536/nb=32. The HAL checks the signature so it cannot silently read an older overlay. The counters reset when a new job starts and freeze after completion.

| Field | Meaning |
| --- | --- |
| cycles | Active clock cycles, including startup and drain |
| q_full, s_full | Cycles a weight or scale FIFO write was requested while full, summed as an any-lane event |
| q_empty, s_empty | Cycles a weight or scale FIFO read was requested while empty, summed as an any-lane event |
| out_full | Cycles a compute output FIFO write was requested while full |
| slots | Cycles with a successful Q FIFO read in any lane |
| w/s/x_ar_stall | Cycles with an AXI read address valid but not accepted on weight, scale, or activation ports |
| w/s/x_r_beats | Accepted AXI read beats on each port |
| w/s/x_r_gap | Cycles with outstanding read beats and no RVALID on each port |
| act_cycles, compute_cycles | Activation-load and compute process active spans |

Counters indicate stalls at the instrumented interfaces. `r_gap` includes DDR latency and interburst gaps; it does not by itself identify DDR bandwidth saturation. `q_empty` and `s_empty` are the direct tests for compute waiting on weights. Compare the three shapes on the same overlay and model. The host `PollWait` value includes FPGA execution and CPU polling delay; compare it with `cycles / 250000` in milliseconds.
