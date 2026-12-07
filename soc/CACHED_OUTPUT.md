# F250 cacheable output experiment

Software-only branch `gemm-q4-f250-cached-output`, based on decode phase profiling
at `515a62fb8`. Use the existing F250 `_co16_bw` overlay. No HLS, Vivado or
bitstream build is required.

`SOC_GEMV_OUTPUT_CACHEABLE=0` (default) retains the existing BO flags.
`SOC_GEMV_OUTPUT_CACHEABLE=1` requests `XCL_BO_FLAGS_CACHEABLE` only for the
output work buffer. Weight, scale and activation allocations remain unchanged.
The switch is read at backend initialization; use a new process to change it.
Only literal 0 and 1 are accepted. Allocation, unsupported reported flags, or
sync failures return an error; strict mode aborts rather than silently reverting.

Before every FPGA job, the cached output range is synchronized TO_DEVICE to
clean CPU cache lines. After confirmed completion, it is synchronized
FROM_DEVICE before the existing memcpy into llama.cpp memory. The CPU never
writes this BO during normal inference. No clean is performed after FPGA writes.
The buffer is still allocated once, reused and grown as needed, including across
GEMV, fused SwiGLU and prefill jobs. This does not cache old inference results or
allocate an additional weight cache.

XRT 2022.2's ZOCL driver performs cache maintenance in `zocl_sync_bo_ioctl` and
returns the original user flags from `zocl_info_bo_ioctl`:
https://github.com/Xilinx/XRT/blob/2022.2/src/runtime_src/core/edge/drm/zocl/zocl_bo.c
The logged requested/reported flags confirm the API request, not actual CPU
page-table attributes. Host mocks cannot establish the board driver's mapping
or DMA coherence; board reference verification and repeated inference remain
required before enabling this by default.

## Measurements

The latest fused job measured output_copy 0.310810 ms for 18,432 bytes, about
59.3 MB/s, versus total 1.9544 ms. Cacheable reads may reduce this cost, but their
cache maintenance may offset the gain. No performance gain is assumed.

The new `output_prepare` phase measures the pre-device output synchronization.
Compare `output_prepare + output_sync + output_copy`, total job time and decode
graph time. Do not report the copy-only improvement as net speedup. The existing
phase summarizer accepts both the old and new CSV formats. Poll time includes
execution and CPU completion observation, not just FPGA execution.

## Build on Mario

```bash
cd /misc/scratch/np26753/project/soc-project-f250-cached-output
bash soc/build_cached_output.sh
```

This builds one CLI and packages it with the run/summary scripts, build commit,
working diff and SHA256SUMS. Transfer the reported package through the Mac as
usual, extract as xilinx into a new `/tmp/f250-cached-output.XXXXXX` directory,
verify checksums, then install under `/soc_final/gemm_board/` as root.

## Run on board

Leave the burst-write overlay loaded. From the installed package directory,
as root:

```bash
sha256sum -c SHA256SUMS
bash run_cached_output.sh
```

The script checks the overlay, PL clock and CPU frequency, then uses CPU0 only,
one thread, fixed 300 MHz CPU, the accepted fast-4608 model, KQ enabled,
original V accumulation and flash attention enabled. It does not reprogram the
FPGA or change CPU frequency.

It first runs a short cached-output reference verification using the existing
ordinary GEMV tolerance and fused SwiGLU verifier. This is a smoke check, not a
bit-exact proof. It then disables verification and runs default/cached/cached/
default with identical layer and per-job profiling. Each run generates 48 tokens;
the summary keeps the last 32 decode graphs and last 32 calls per tensor after
warmup. Startup and prefill are not used to claim a decode improvement.

The script prints progress every 30 seconds while the CLI runs. Logs start in
`/dev/shm/cached-output.XXXXXX` and are copied beside the package on completion
or failure. It reports graph CPU/FPGA-host time and a per-shape output-path table.
Both cached runs should show a repeatable net reduction before promotion. Keep
cacheable output opt-in pending real board correctness and performance results.

## Local validation

- `python3 soc/tests/run_cached_output.py`: ASan/UBSan, real adapter/HAL with
  separate CPU/device views; output-only flags, repeated reuse, growth/shrink,
  ordinary/fused/prefill, synchronization order and failure handling.
- `python3 soc/tests/run_decode_phases.py --graph-binary <test-decode-profile-graph>`:
  timing accounting including output_prepare, unchanged HAL transaction counts,
  failures, and real GGML emulation outputs identical with profiling on/off.
- `python3 soc/tests/run_poll_profile.py`: polling regression tests.

The cache model deliberately keeps CPU reads stale until FROM_DEVICE sync. It
validates application ordering, not the physical board's cache implementation.

## Board validation reported December 7, 2026

The user supplied a successful full `benchmark.py` result with cacheable output
ON, the F250 burst-write overlay, direct NEON KQ, original V accumulation and
flash attention ON, one CPU core at 300 MHz:

| Metric | Result |
| --- | ---: |
| Quality | 41.0% (20.49/50) |
| Prefill | 10.14 tok/s |
| Decode | 8.85 tok/s |
| TTFT median / p95 | 3407.2 / 4036.3 ms |
| Prompt / generated tokens | 3827 / 1069 |
| Wall time | 521.64 s |
| Peak RSS | 1037.1 MB |
| Exit | 0 |

Board result: `/soc_final/gemm_board/q4-f250-cached-output.IBuA8O/full-benchmark.qqqBtm`.
This is the accepted runtime baseline; the source default remains off, so set
`SOC_GEMV_OUTPUT_CACHEABLE=1` explicitly. These figures are transcribed from
user-provided output; the raw result files have not been fetched into this branch.
The full-benchmark comparison with 7.91 tok/s includes burst-write hardware and
cacheable-output software, not caching alone. A separate controlled A/B found
169.808 -> 157.675 ms per profiled decode graph, with output-path savings
explaining approximately 12.25 ms/graph.
