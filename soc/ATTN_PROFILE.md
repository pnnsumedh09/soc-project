# F250 CPU flash-attention profiling

Base: `a288e952c`, matching the existing F250 `_co16` overlay. This is a software-only diagnostic for the measured ~71 ms CPU flash-attention cost across six layers. Keep `-t 1 -tb 1`, core 0, and `SOC_SWIGLU=1`.

`SOC_ATTN_PROFILE=1` enables sampling inside the existing decode kernel. Prefill and multi-thread calls are excluded. `SOC_ATTN_PROFILE_PATH` selects an append-only log (default stderr), and `SOC_ATTN_PROFILE_STRIDE` selects one in N valid query/key pairs (default 32; range 1..4096). Sample positions rotate between attention calls.

Each `event=ATTENTION` record covers one complete attention operation, including all head/chunk calls in the split-KV path. It includes the actual K/V types, query-head count, KV column count, valid/masked/invalid pair counts, sample count, and full attention wall time. Printing occurs after the timed operation. With profiling off the inner-loop timing operations compile out.

Sampled phases:

- `kq_ns`: key address calculation and K dot Q.
- `softmax_ns`: score scaling, optional softcap, mask addition, maximum comparison and expf.
- `value_ns`: optional accumulator rescale, V conversion when required, and weighted V accumulation.

Mask scanning, Q preparation, the scalar S update, final normalization and output handling are outside the three sampled phases but inside full wall time. Timings include clock-call overhead. `clock_pair_min_ns` is an empty clock-pair calibration, not a value subtracted from the samples. Extrapolated phase totals are estimates, not exact cycle counts. Compare sample strides 32 and 128 and compare graph time with the disabled run. Unstable rankings or estimates far larger than full wall time require a lower-overhead method, not an optimization based on those numbers.

## Native validation

```bash
python3 soc/tests/run_attn_profile.py
```

This builds the real GGML CPU kernel and compares output bytes with profiling off/on. Cases cover F16/F32 KV, grouped heads, short and split-KV contexts, masks, invalid row indices and three sample strides. It also checks that prefill and multi-thread runs emit no inner-loop records. Native results do not establish A53 timing or speedup.

## Mario build

Use a separate worktree based on branch `gemm-q4-f250-attn-profile`. No Vitis or Vivado command is needed:

```bash
cd /misc/scratch/np26753/project/soc-project-f250-attn-profile
bash soc/build_attn_profile.sh 2>&1 | tee attn-profile-build.log
```

The script prints `SOFTWARE PACKAGE:` with a unique tar.gz containing the renamed CLI, board runner, summarizer, build commit/diff and checksums. Transfer that package via the Mac as before. Extract it into a new `/tmp/co16-attn-profile.XXXXXX` directory on the board and run `sha256sum -c SHA256SUMS` there.

## Board installation and run

Copy the three new files (`llama-cli-attn-profile`, `run_attn_profile.sh`, `summarize_attn_profile.py`) from the verified temporary directory into `/soc_final/gemm_board/q4-f250-compute-order/`. Keep the package's checksum and build records in the temporary directory. The existing CLI/server and bitstream are not replaced.

With the matching F250 co16 overlay loaded and no other inference process running, use the root PYNQ environment:

```bash
cd /soc_final/gemm_board/q4-f250-compute-order
bash run_attn_profile.sh
```

The runner checks the loaded bitstream and clock, then uses the same prompt for three short runs: sampling off, stride 32, stride 128. Each uses one CPU thread, core 0, fused SwiGLU and 16 generated tokens. Detailed logs go to RAM during inference and are copied to a unique results directory afterward. This is a diagnostic comparison, not a full benchmark or a new throughput claim. The summary uses the last 48 attention calls (eight decode tokens for this six-attention-layer model).
