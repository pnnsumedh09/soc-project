# F250 compute-order polling diagnostic

This software-only diagnostic targets the existing F250 co16 hardware and matching compute-order weight packing. No new bitstream is needed. Enable it with `SOC_GEMV_PROFILE=1`; disable full tracing and modeled bandwidth with `SOC_GEMV_TRACE=0 SOC_GEMV_BANDWIDTH=0`.

Each submitted HAL job emits one flushed stdout `event=POLL_PROFILE` record after the completion-polling window. It contains a unique job number, M, 32-element block count, logical N, fused SwiGLU and compute-order flags, completion/timeout, polling count, elapsed monotonic time, polling-thread CPU time, and Linux per-thread voluntary/involuntary context-switch deltas. Nonzero `wall_errno`, `cpu_errno`, or `csw_errno` means the corresponding measurement is unavailable; its zero values must not be interpreted as observations. Context-switch counters are unavailable on non-Linux hosts.

The samples bracket START and polling; there are no new prints or register reads inside the polling loop. Clock/counter sampling adds overhead at the boundaries. CPU-time and context-switch windows are slightly wider than the wall-time window. A small negative wall-minus-CPU value is possible. Logging after the window still affects overall application time and existing XRT phase totals, so use this run for diagnosis, not final benchmark speed claims.

A large wall-minus-thread-CPU gap accompanied by context switches supports host scheduling delay. It does not reveal when the FPGA actually completed. A small gap with long elapsed time does not distinguish compute stalls, DDR stalls, slow MMIO, or CPU clock effects. Hardware completion-cycle and stall counters are needed to separate those causes. The `done` label means HAL observed completion status, not that subsequent kernel status or numerical verification passed.

Run host checks with `python3 soc/tests/run_poll_profile.py`. They exercise enable/disable behavior, elapsed versus CPU time during sleep, errno preservation, wire flags, timeout, and unchanged HAL transaction counts. The board/Linux measurements still require an actual board run.

On the board, keep the existing co16 overlay loaded and use a newly built matching executable. Redirect all output to `/dev/shm/co16-poll-profile.log` to avoid terminal and SD-card logging during the run. Use one CPU thread, core 0, the same fast-4608 model, and 16 generated tokens. Then summarize with:

```bash
python3 soc/tools/summarize_poll_profile.py /path/to/co16-poll-profile.log --last 4
```

The summary selects decode (N=1) only and groups by shape and mode. For fast-4608, fused gate/up is M=9216, blocks=32; FFN-down is M=1024, blocks=144; output projection is M=65536, blocks=32. Compare wall time, CPU time, and switch deltas within each group, not across different shapes.
