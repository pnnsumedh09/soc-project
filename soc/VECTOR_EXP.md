# F250 decode vector exponential experiment

Branch: `gemm-q4-f250-attn-vector-exp`, based on register KQ commit `1e3213fd1`.
The accepted reference is register KQ + register V + cached output, 9.60 decode tok/s and 41.0% quality on the full benchmark. See REGISTER_KQ.md.

## Change and scope

`SOC_ATTN_VECTOR_EXP=1` opts into four-wide `ggml_v_expf` for decode attention. Default is OFF. This is approximate and may change generated text or benchmark quality.

The existing register V path stages a pointer, rescale flag and exponential argument per valid key. The new pass resolves four exponentials at a time in that same buffer. It then updates the softmax denominator sequentially in its original order. The existing register V kernel retains the original per-update FP16 rounding. Running maxima, score scaling, softcap, masks, row selection and sink handling retain their previous order. Sink exponentials remain scalar. Groups containing non-finite arguments use scalar expf.

Requires the existing register V eligibility: AArch64 NEON with FP32 FMA and FP16 conversion, without native FP16 vector arithmetic; F16 V, DV=64, one query token, one CPU thread, 1..4096 KV columns, no reference mode or inner-pair profiler. Register KQ is independent, but stays ON in this experiment. Other shapes and prefill fall back unchanged. Whole-node profiling works; inner-pair profiling selects the original path.

No extra persistent scratch allocation, CMA buffer, weight layout, HAL, model or FPGA change. Keep the existing `_co16_bw.bit` overlay at 250 MHz and CPU0 at 300 MHz.

## Numerical validation

The unit test compares one million exponential arguments in [-110,0] with scalar expf (test bound 4 ULP), special-value handling, tails, and online softmax sequences through 4096 keys. A scalar version of the staged pass must reproduce the interleaved reference sum and FP16 V accumulator exactly. The vector version checks normalized V error <= 1e-3 and relative sum error <= 3e-6 on these cases.

The graph checker covers F16/F32 K/V, masks, indexed/invalid rows, all-masked rows with sinks, bias slopes, softcaps, sinks, KV lengths 1/3/4/5/31/256/513/4097, dimensions 64/128, one/two query tokens, one/two threads, and register V/KQ toggles. Unsupported configurations must produce byte-identical output; eligible configurations have a test bound abs(delta)/(1+abs(reference)) <= 1e-3. These are test thresholds, not universal numerical guarantees or model-quality approval.

Local ARM Release and Debug address/undefined-behavior sanitizer checks passed (leak detection disabled): sampled exp max 2 ULP; maximum unit-test normalized V error 1.53e-5; maximum complete-graph normalized error 3.83e-8. Mac timings are not board performance measurements. Mario compilation and board correctness, timing and benchmark quality are still required.

## Mario build

From the experiment worktree:

```bash
bash soc/build_vector_exp.sh
```

This builds and packages both `llama-cli-vector-exp` and `llama-server-vector-exp`, the numerical tests, A/B runner and full benchmark wrapper. No Xilinx tools or hardware rebuild are needed. The package includes SHA256SUMS, checkout commit and tracked diff.

## Board sequence

Transfer through a user-owned `/tmp/f250-vector-exp.XXXXXX` directory, check SHA256SUMS and install separately under `/soc_final/gemm_board/`. As root in the PYNQ environment, with no other llama process running and the burst-write overlay loaded:

```bash
bash run_vector_exp.sh
```

The runner checks numerical correctness first, then performs scalar/vector/vector/scalar runs. CPU0 is pinned; CPU frequency is checked but never changed. All accepted optimizations remain on. Inner timers are disabled; reports use the last 32 decode graphs. Approximation can change generated tokens, so profile results alone do not approve the change.

If correctness and end-to-end A/B timings justify continuing:

```bash
bash run_vector_exp_benchmark.sh 1
```

For the scalar reference using the same new binary:

```bash
bash run_vector_exp_benchmark.sh 0
```

Full benchmark wrappers use the same model, one thread, flash attention, batch 512 and microbatch 8 with profiling disabled. Keep the accepted register-KQ package for rollback. Do not make vector exp a default before checking full benchmark quality and speed.

## Board correction: explicit fused denominator update

The first board package PQDPdU stopped at `Staging changed scalar arithmetic`, before timing. Inspection of its actual ARM ELF showed the test reference used `fmadd`, while `soc_resolve_exp_steps` used separate `fmul` and `fadd` instructions. The scalar sum update in the shipped attention kernel also uses `fmadd`. The rearranged helper let GCC split the conditional multiplication from the addition, introducing an extra rounding.

The helper now uses explicit `std::fma(sum, ms, vs)`. The check remains exact for scalar staging. A dedicated regression (up to 513 steps) must distinguish fused from separate rounding and match the fused reference. Mismatch messages now distinguish denominator errors from FP16 V errors and print the first failing case. This is a production arithmetic correction, not a relaxed tolerance. Board rerun is still required; no FPGA change.
