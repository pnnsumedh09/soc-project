# GEMV/GEMM dispatch and FPGA diagnostics

## Hardware baseline for the diagnostic run

`gemm-q4-f150-fpga-debug` and `gemm-q4-f150-lfm-submit` use the validated flattened F150 kernel and testbench
from `1ab20844a`. Its HLS/Vivado scripts now default to Q4 and 150 MHz; explicit
environment settings still override those defaults. The higher-frequency
experiments are preserved on `gemm-q4-clock-experiments` at `6ee7b6dac`.

The software diagnostics require no new bitstream. Use the matching existing
`soc/hw/out/gemm_q4_f150_b64_o8.bit` and `.hwh`, and verify the loaded PL0 clock
is approximately 150 MHz. Rebuild the diagnostic `llama-cli`/`llama-server`
from this branch. The older executables committed under `deploy/` predate the
diagnostics; use the new `build-ultra96-q4-debug/bin/` outputs for this test.

## Trace events

The submission branch enables verbose stdout tracing by default for grader
diagnostics. No environment flag is required. `SOC_GEMV_TRACE=0` explicitly
disables progress messages; errors and the bandwidth summary still print.
Logging and flushing affect timing.
All SoC trace/error events, summaries and backend diagnostics use stdout and
are explicitly flushed, including before a strict-mode abort. Normal upstream
llama.cpp logging is unchanged. Separate stdout and stderr when checking this;
merging them with `2>&1` cannot establish which stream received a diagnostic.
Rebuild llama-cli/llama-server to use it. The hardware and register map are unchanged.

The XRT backend discovers its control interface by scanning
`/sys/class/uio/uio*/maps/map0`. It requires a unique map at `0xa0000000`,
size at least `0x10000`, and offset zero, then opens the corresponding
`/dev/uioN`. UIO numbering can differ between boards. Names such as `fabric`
are not used as a substitute for address validation. No runtime setting is
needed for the grader. This fixes the run-274 failure reading the absent
`/sys/class/uio/uio4/maps/map0/addr` before any FPGA submission.

`SOC_GEMV_UIO_DEVICE` and `SOC_GEMV_UIO_SYSFS` remain explicit overrides.
With only one set, the other path is derived from its `uioN` identifier;
nonstandard aliases require both paths. Explicit overrides are validated and
do not silently fall back to discovery. Clear old overrides to test discovery.
When no matching UIO binding exists, the XRT backend opens `/dev/mem` and
maps the 64 KiB control window at physical address `0xa0000000`. This removes
the grader's device-tree dependency for control registers. The existing lock
file serializes jobs in either mode. Explicit UIO overrides and ambiguous
matches remain hard errors. Direct mapping still requires `/dev/mem` access
and a correctly programmed FPGA; it does not load an overlay. The legacy
u-dma-buf adapter is unchanged.
Set `SOC_GEMV_CONTROL_MODE=devmem` on the board to test direct mapping even
when UIO is present. The default is `auto`; UIO overrides cannot be combined
with forced direct mapping.

Each line starts with `[soc-fpga] pid=... call=... time=... event=...`.
`call` identifies one logical GGML matmul execution, logged once by worker 0.
`call=0` is setup outside that worker's matmul, including initialization that
another worker wins through pthread_once. Time is monotonic seconds.

The CPU continues executing the host program while it submits and waits for
FPGA work. These events describe operation dispatch and hardware handshakes.

| Location | Events and meaning |
| --- | --- |
| `ggml/src/ggml-cpu/ggml-cpu.cpp`, CPU backend initialization | `BUILD_HOOK` shows compiled support and weight bits; `CPU_BACKEND_INIT` shows the CPU backend containing the hook was created. A build without the hook prints `ggml_soc_hook=0`. |
| `ggml/src/ggml-cpu/ggml-cpu.c`, graph execution | `MATMUL_ENTER` gives tensor name, weight name/type, M/K/N and GEMV/GEMM mode. `DISPATCH_RETURN` marks worker 0 returning from the operation. |
| Same file, early CPU dispatch and eligibility | `CPU_PATH reason=...` identifies extra CPU backend, Hadamard, tiled, llamafile, MUL_MAT_ID, or the first failed eligibility condition. `CPU_KERNEL` identifies the later CPU kernel. |
| Same file, SoC hook | `HOOK_ACCEPT`, `CPU_ACTIVATION_READY`, `HOOK_RETURN`. Acceptance means the software entry was selected; it does not establish successful hardware execution. |
| `soc/sw/gemv/soc_gemv.c`, initialization | `CONFIG`, `BACKEND_SELECTED`, `BACKEND_INIT_BEGIN`, `BACKEND_INIT_OK`, `BACKEND_INIT_ERROR`, `CPU_ONLY`. These show enable/verify/strict settings and FPGA versus emulation selection. |
| Same file, weight cache | `CACHE_MISS`, `CACHE_HIT`, `CACHE_STALE`, `CACHE_ERROR`, `CACHE_FULL`, `WEIGHT_REPACK_BEGIN`, `WEIGHT_SYNC_BEGIN`, `WEIGHT_READY`, and repack/sync errors. |
| Same file, job dispatch | `SOC_ENTRY`, `ENGINE_LOCK_WAIT`, `ENGINE_LOCK_ACQUIRED`, `BACKEND_SUBMIT`, `BACKEND_SUCCESS`, `BACKEND_RUN_ERROR`, `CPU_FALLBACK`, `CPU_FALLBACK_DONE`, `SOC_RETURN`. |
| Same file, optional verification | `CPU_VERIFY_BEGIN`, `CPU_VERIFY_DONE`, `VERIFY_ERROR`. CPU reference verification retains the hardware result and is reported separately from fallback. |
| `soc/sw/hal2/soc_gemv_uio.c`, control-interface selection | `UIO_DISCOVERY_BEGIN`, `UIO_CANDIDATE`, `UIO_CANDIDATE_SKIP`, `UIO_SELECTED`. Errors distinguish missing/ambiguous devices, invalid maps, unreadable attributes, and conflicting overrides. |
| `soc/sw/hal2/soc_gemv_backend_fpga_xrt.c`, initialization | `UIO_CONFIG`, `XRT_CONFIG`, `XRT_INIT_STEP`, `XRT_LOCK_OK`, `DMA_PREVIOUS_MARKER`, `XRT_SYMBOL_OK`, `XRT_DEVICE_OK`, `UIO_MMAP_OK`, `UIO_INITIAL_CONTROL`, `XRT_INIT_OK`, `XRT_INIT_ERROR`. Errors include stage, path and errno. |
| Same file, buffers and jobs | `XRT_JOB_ENTER`, `XRT_ALLOC_BEGIN`, `XRT_BO_PROPERTIES`, `XRT_ALLOC_OK`, `XRT_WORK_BUFFERS`, `ACTIVATION_COPY_DONE`, `XRT_SYNC_BEGIN/OK`, `DMA_MARKER`, `HAL_SUBMIT/RETURN`, `XRT_POST_CONTROL`, `OUTPUT_COPY_DONE`. Allocation, mapping, range, sync and ownership failures print dedicated errors. |
| `soc/sw/hal2/soc_gemv_hal.c` | `HAL_ENTER`, `HW_CONTROL_BEFORE`, `HW_REGISTERS_WRITTEN`, `HW_START_WRITTEN`, `HW_FIRST_POLL`, `HW_DONE_OBSERVED`, `HW_STATUS_OK`. Error events cover invalid arguments, shape/address/overlap, busy hardware, timeout, missing status-valid and nonzero kernel status. |

An expected successful FPGA sequence, with other progress lines omitted:

```text
event=MATMUL_ENTER ... mode=GEMV ... N=1
event=HOOK_ACCEPT ...
event=BACKEND_SUBMIT backend=fpga ...
event=HW_START_REQUEST next=write_start_and_poll timing_window_has_no_prints=1
event=HW_START_WRITTEN offset=0x00 value=0x01 deferred_log=1
event=HW_DONE_OBSERVED ... done_seen=1 idle=1 ...
event=HW_STATUS_OK kernel_status=0 output_sync_pending=1
event=OUTPUT_COPY_DONE ... result_in_ggml_memory=1
event=BACKEND_SUCCESS executed_on=FPGA ...
```

`HW_START_WRITTEN` establishes submission. DONE, valid zero kernel status, output
sync/copy, and `BACKEND_SUCCESS executed_on=FPGA` establish successful completion
as reported by the hardware interface. Numerical correctness needs verification.
Emulation prints `executed_on=CPU_EMULATION` and never emits a hardware START.
The HAL logs register values it already reads; it adds no reads of clear-on-read
DONE or status-valid registers. It logs only the first poll, completion or timeout.

For the original mixed Q4/Q8 model, the output projection can print:

```text
event=CPU_PATH reason=weight_type_mismatch weight=output.weight actual_type=q8_0 expected_type=q4_0
```

All existing dispatch, fallback and strict-mode decisions are retained. In this
branch strict mode defaults to one, and aggregate offload stats default to on.
Initialization errors disable offload when
strict mode is zero and abort when it is one. Cache failures still take the
existing CPU path. Unknown DMA completion retains buffers and quarantines the
process; `DMA_QUARANTINE` describes that state.

## Port bandwidth

`PORT_BANDWIDTH` reports estimated useful payload divided by the host's elapsed
time from the START write through observing DONE and IDLE. This includes hardware
startup, compute, memory stalls and pipeline drain, plus CPU polling and scheduling
delay. It excludes activation copies/XRT sync before START and output sync/copy
after DONE. START/first-poll logs are deferred until the timer stops; their printed
timestamps are emission times. No printing occurs inside this timing window.

These are job-average effective payload rates, not measured AXI beat rates or
individual-port active-transfer rates. `byte_source=HLS_N8_model` and
`axi_counters=0` explicitly identify this limitation. Bus padding, burst overhead,
handshake stalls and port utilization cannot be measured by these software logs.
Those require AXI hardware monitoring and a new hardware build.

For M rows, B=K/32 blocks, N columns and T=ceil(N/8), successful jobs model:

| Port in this design | Direction | Estimated useful bytes |
| --- | --- | --- |
| `m_axi_weights` -> HP0 | Read | M * B * T * 16 for Q4, or * 32 for Q8 |
| `m_axi_scales` -> HP1 | Read | M * B * T * 2 |
| `m_axi_activation` -> HP2 | Read | N * B * 34 |
| `m_axi_output_r` -> HP3 | Write | M * N * 4 |

The weight/scale loaders reread the matrix for each eight-column tile; therefore
N=9 means two complete reads. Allocator padding and CPU cache synchronization bytes
are not included. The existing `weights streamed` statistic now also includes T.

Rates are decimal GB/s: bytes / nanoseconds. All ports use the same job interval.
The `port=all` line sums read and write payloads over that interval. Summaries
separately report GEMV, GEMM and ALL, using total bytes divided by total measured
time, rather than averaging individual job rates. Only HAL jobs with DONE, IDLE,
valid status and kernel_status=0 contribute; failed or zero-time samples do not.
A later XRT output-sync failure can still cause CPU fallback for such a completed
hardware job. CPU emulation never contributes bandwidth samples.

```text
event=PORT_BANDWIDTH scope=job mode=GEMM port=m_axi_weights mapped_to=HP0 direction=read jobs=1 estimated_payload_bytes=... elapsed_ns=... effective_GBps=... byte_source=HLS_N8_model timing=host_start_to_done axi_counters=0
event=PORT_BANDWIDTH scope=summary mode=ALL port=m_axi_weights ...
```

Bandwidth collection defaults to on. For timing runs use `SOC_GEMV_TRACE=0`:
per-job prints stop while the aggregate summary still prints on normal exit.
`SOC_GEMV_BANDWIDTH=0` disables both the bandwidth collection and prints.
With no successful timed FPGA jobs, the summary says
`PORT_BANDWIDTH_UNAVAILABLE reason=no_successful_timed_FPGA_jobs`.
No change to the bitstream is required for these software estimates.

## Local validation

`soc/tests/test_trace_graph.cpp` executes Q4 N=1, N=3 and N=9 through the real GGML
graph and hook, plus a Q8 CPU operation, using two workers and CPU emulation.
It also supports runs with offload disabled and tracing disabled.
`test_trace_hal.c` uses mock registers for success, timeout, invalid status,
kernel error, shape rejection and register-read counts.
`test_trace_xrt_init.c` is compiled with `SOC_GEMV_XRT_TEST` and tests initialization
errors against temporary sysfs/lock paths and a successful direct control map
against a sparse simulated memory file and fake XRT library.
These tests do not execute FPGA hardware.
`test_trace_stdout.c` also supports an `abort` argument so a test runner can
capture stdout and stderr separately and verify diagnostics survive SIGABRT.

Run `python3 soc/tests/test_uio_discovery.py` with a native C compiler. It uses
temporary sysfs trees to test changed UIO numbers, symlinked class entries,
mapping validation, missing/duplicate matches, and explicit overrides. It also
tests XRT initialization with a missing library, then with no UIO binding and
a simulated physical control map. It checks stdout diagnostics and errno.
It performs no real FPGA computation.
