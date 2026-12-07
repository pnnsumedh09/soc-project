# F250 decode preparation and completion timing

Branch: `gemm-q4-f250-decode-phases`, based on burst-write commit `78bc514ed`.
Software only: use the already installed `_co16_bw` overlay. CPU remains one
core at 300 MHz; FPGA remains 250 MHz. Arithmetic, packing and FPGA register
transactions are unchanged.

Set `SOC_DECODE_PROFILE_PATH` to a fresh CSV path to enable per-job timing.
Leave it unset to disable it. The GGML hooks start the frame immediately before
activation quantization for an eligible single-thread N=1 job, and end it after
the result returns to GGML. Fused jobs report physical M (gate and up combined).
N=1 is the classification, so a one-token prompt graph can also qualify.

Each completed record is flushed immediately; server shutdown is not needed.
The CSV has tensor name, shape, fused flag, backend result, completeness, poll
count, all phase durations and total elapsed ns. Missing phases are -1, never
zero. A failed or incomplete record is rejected by the summary tool. Strict-mode
abort/quarantine can prevent the current job from reaching the end hook; earlier
records remain flushed. There is no live-loop printing.

| Phase | Boundary |
| --- | --- |
| quantize | GGML input conversion to Q8_0 |
| dispatch_pre | Conversion done to cache wrapper entry |
| cache_lookup | Wrapper checks, lock wait and cache lookup, including any repack |
| backend_entry | Cache lookup done to XRT adapter entry |
| buffer_setup | BO lookup and work-buffer capacity checks/allocation |
| activation_copy | Copy packed input into XRT buffer |
| activation_sync | XRT sync to device |
| ownership_before | Mark DMA ownership before HAL submission |
| register_submit | HAL validation, register programming and ordering before START |
| poll_wait | Existing timer: just before START write until CPU observes DONE and IDLE |
| completion_status | Completion observation to HAL return, including status reads |
| ownership_after | Post-run control check and ownership marker |
| output_sync | XRT sync from device |
| output_copy | Copy result into GGML output |
| backend_tail | Remaining XRT adapter work |
| dispatch_tail | Stats, verification if enabled, unlocking and return to GGML |

`poll_wait` is host-observed elapsed time, including MMIO start, CPU polling and
completion-observation delay. It is not a fabric cycle counter and does not
separate loader, compute and output stalls inside the FPGA. The existing HAL
start/end timestamps are reused; this feature adds no AXI register reads and no
clock calls inside the polling loop. Other boundary timers have overhead, which
is not subtracted. Logging after the final timestamp is outside the CSV total
but inside the surrounding graph timer.

## Build and board use

On Mario, no Xilinx tools are needed:

```bash
bash soc/build_decode_phases.sh
```

It prints a tar package containing `llama-cli-decode-phases`, the run script,
summary script and source commit/diff checksums. Install that package in a new
board directory, verify SHA256SUMS, then as root run:

```bash
bash run_decode_phases.sh
```

The runner checks the burst overlay and CPU0 frequency without reprogramming or
changing clocks. It uses the same binary/model/flags in a control run and a phase
run. Both have graph-stage profiling enabled; node/attention/poll tracing and
verification are off. KQ is enabled, original FP16 V accumulation retained,
flash attention on, `-t 1 -tb 1`, CPU affinity 0, `-b 512 -ub 8`, 48 generated-token
limit and the same compiler prompt. These two runs estimate measurement overhead,
not a new hardware performance comparison.

Logs first go to /dev/shm and are copied beside the script on success or failure.
The summary discards the first two calls per tensor/shape, then keeps the last 32
remaining calls per tensor/shape and groups them by M, nb and fused flag. It prints
a detailed fused-FFN phase breakdown. Full raw CSV is retained for inspection.
Re-summarize with:

```bash
python3 summarize_decode_phases.py decode-phases.XXXXXX/2-phases/jobs.csv
```

## Validation

`python3 soc/tests/run_decode_phases.py` compiles the real XRT adapter and HAL with
mocked device operations. It checks injected quantization/sync/poll delays land in
the right phases; all phases sum exactly to total; N>1 is filtered; errno and
output copies are preserved; enabled/disabled modes retain the same register
transaction counts; failures are incomplete and rejected by the summary.
Address and undefined-behavior sanitizers are enabled.

Build `test-decode-profile-graph` in `soc/tests/attn-profile`, then pass its path
with `--graph-binary` to that test runner. This exercises the actual GGML ordinary
and fused hooks using the emulation backend, checking byte-identical results
on/off and N=1 filtering. Emulation records correctly lack FPGA timing and are
incomplete. Existing polling-profile tests also pass. Local tests do not establish
board timing; the ARM build and board run remain required.
