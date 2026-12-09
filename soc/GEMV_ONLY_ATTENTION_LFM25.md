# F250 GEMV-only attention design with LFM2.5

This branch records the board-validated configuration. The hardware source is
`2a9163d5d` on `gemm-q4-f250-attn-gemv-only-area`; the columnwise ARM binaries
were built from `b66106f4cfbfbd8724ea105a77ab5da197a164c2`. This branch
adds the LFM2.5 board runner and results without changing either engine.

## Hardware

- Ultra96-V2, `xczu3eg-sbva484-1-i`; PL0 at 250 MHz. The board runner checks
  one CPU core at 300 MHz.
- Q4_0 GEMV IP: one 32-element dot pipeline, 16 rotating accumulator contexts,
  one activation column buffer, compute-order weights, fused SwiGLU, and
  contiguous decode output writes. The IP rejects N>1 and row-order jobs.
- Attention IP: FPGA KQ, softmax, and value accumulation for supported decode
  calls; the software retains CPU fallback for unsupported calls.
- HP0 carries Q4 quant words and attention keys; HP1 carries Q4 scales and
  attention values; HP2 carries Q8_0 activations and attention input; HP3
  carries results. The CPU controls the IPs through HPM0. GEMV control is at
  `0xA0000000`; attention control is at `0xA0010000`.
- GEMV weight and scale interfaces request up to 64-beat AXI reads with eight
  outstanding requests. The attention IP uses the same PL0 clock.
- Prefill matrix columns are submitted as separate N=1 GEMV jobs by
  `SOC_GEMV_COLUMNWISE=1`; decode and fused SwiGLU use N=1 hardware jobs.

The combined routed build met its 250 MHz timing constraints:

| Resource | Used | Ultra96-V2 capacity | Utilization |
| --- | ---: | ---: | ---: |
| CLB LUTs | 36,741 | 70,560 | 52.07% |
| CLB registers | 59,983 | 141,120 | 42.50% |
| Block RAM tiles | 46 | 216 | 21.30% |
| DSPs | 146 | 360 | 40.56% |

The GEMV IP HLS estimate was 161 BRAM18, 43 DSP, 25,059 FF, and 20,076 LUT;
its estimated top clock was 3.570 ns. HLS resources are not additive with the
combined routed totals. Against the same combined design with GEMM enabled,
the GEMV-only build saves 1,550 routed LUTs, 5,087 registers, 23 BRAM tiles,
and 8 DSPs.

Bitstream stem:
`gemm_q4_f250_b64_o8_l16_sg_co16_bw_gemvonly_attn1`.
The `.bit` SHA-256 is
`0d0f7a2b299badee9ad209ae003d2d7b28de3a7703cb3b4ea602a11c482ab182`;
the matching `.hwh` SHA-256 is
`0aeb104a3768d84c54a1773adf96193dd8ce40b82628338af0b5d4b45165b2c1`.
They are installed in `/soc_final/gemm_board/q4-f250-gemv-only-attention/`.
The matching Mario build is in
`/misc/scratch/np26753/project/soc-project-f250-attn-gemv-only-area/`.

## Software and model

The measured run used the ARM package `attn-columnwise-lfm2-software.tar.gz`,
built from the source commit above. This branch's software build script writes
`gemv-only-attn-lfm25-software.tar.gz` when rebuilt. The measured CLI SHA-256 is
`a09ab732ecbfbbd63c0aee860bce576ec438044867dc936a3454b48cef0d5696`;
the measured server SHA-256 is
`428a2fd9aa1c333d1d224bc17b50e4c4a4a02bc10c550cfd7a5639299bde10b7`.
The board runner enables the FPGA backend, columnwise GEMV, fused SwiGLU,
cacheable output, FPGA attention, and the previously validated CPU attention
fallback settings. It pins one CPU thread, batch 512, microbatch 8, and Flash
Attention. The branch's `soc/build_attn_columnwise.sh` packages both runners;
copy them alongside the binaries and bitstream before using
`run_gemv_only_lfm25.sh quick` or `full`. The measured board run used a copy
of `run_lfm2_columnwise.sh` with its model and bitstream paths changed to the
same values as the new runner.

Board model:
`/soc_final/gemm_board/models/LFM2.5-350M-QAD-Q4_0-output-q4.gguf`.
The local GGUF copy has SHA-256
`7072a8b7dcd0f8b7e5cc36f501971766c426cf2b774f370a357abfa523a2544d`;
the board runner writes its own model hash into each result directory.

## Full board benchmark

The full `benchmark.py` run exited 0. Results are in
`/soc_final/gemm_board/q4-f250-gemv-only-attention/lfm2-columnwise.JXxQc7/`.
The directory retains the old runner prefix; the run used the LFM2.5 model.

| Metric | Result |
| --- | ---: |
| Quality, 50 public items | 47.1% (23.57/50) |
| HellaSwag / ARC-Easy / IFEval | 23.7% / 49.1% / 90.0% |
| Prefill | 13.45 tokens/s |
| Decode | 11.8 tokens/s |
| Median / p95 TTFT | 2505.3 / 2828.7 ms |
| Prompt / generated tokens | 3923 / 709 |
| Benchmark wall time | 376.6 s |
| Peak RSS | 1062.9 MB |

The previous LFM2-fast-4608 run on this bitstream scored 40.0% with 13.67
prefill and 11.6 decode tokens/s. Different generated-token counts make the
whole-run wall times unsuitable as an isolated hardware speed comparison.
