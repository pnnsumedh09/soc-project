# Weight read burst experiment

This branch changes only the HLS maximum AXI read burst length for Q4 weight data from 64 to 256 beats. Scale reads remain at 64 beats, and both interfaces keep eight outstanding reads. The 250 MHz GEMV schedule, compute-order cache, fused SwiGLU, attention engine, and F2D3 diagnostic counters are inherited from `gemm-q4-f250-attn-gemv-counters`.

`SOC_GEMM_WEIGHT_READ_BURST` sets the weight limit in `soc/hw/gemm/build_hls.tcl`; the combined build sets it to 256. This is an upper bound. HLS may issue shorter reads because of 4 KiB boundaries or its generated access pattern. The package includes `AXI_READ_SETTINGS.txt` so the build setting can be checked on the board. The existing `b64` artifact stem follows the scale and default interface setting; use the package hash and checkout commit to distinguish this experiment from the baseline.

Rebuild GEMV HLS and route the combined overlay. Reuse the exported attention IP with `SOC_ATTENTION_RESUME_BUILD`, but leave `SOC_GEMM_RESUME_EXPORT` unset because the GEMV AXI interface changed. Compare the new overlay with the F2D3 counter baseline using the same board, model, prompt, CPU frequency, and CLI options. The deciding measurements are `w_r_gap`, `cycles`, and `slots` for fused M=9216/nb=32 and FFN down M=1024/nb=144. Confirm routed timing, numerical verification, and benchmark quality before interpreting throughput.

## Board result

The 256-beat package was built from `f63d490362f97fc97e03be3c43a38eefb448db99`. Routed timing met 250 MHz with WNS +0.284 ns. `run_attention_engine.py` exited 0 on the board and saved results in `/soc_final/gemm_board/q4-f250-wburst256.IRjLyX/attention-engine.iccb5lm3`. The 64-beat counter baseline is `/soc_final/gemm_board/q4-f250-gemv-counters.Duxx23/attention-engine.31pj7izn`. Both used the same model and test script. Values below are medians of the first eight decode calls for each shape in `2-fpga-1/cli.log`.

| Job | 64-beat cycles | 256-beat cycles | 64-beat weight R-gap cycles | 256-beat weight R-gap cycles |
| --- | ---: | ---: | ---: | ---: |
| Fused gate/up, M=9216 nb=32 | 378545 | 378604 | 80059 | 80841 |
| FFN down, M=1024 nb=144 | 198131 | 197312 | 33374 | 33621 |
| Output, M=65536 nb=32 | 2664512 | 2665159 | 563493 | 565211 |

Every call completed the expected number of compute slots. Increasing the configured maximum weight burst length did not reduce weight response gaps or materially improve job time. One 256-beat fused call had host elapsed time above its hardware cycle count; medians avoid giving that outlier undue weight. The experiment does not show the actual ARLEN distribution, so it cannot distinguish unchanged issued burst lengths from a DDR/interconnect limit. Keep the 64-beat counter overlay as the hardware baseline.
