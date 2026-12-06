# Validated F250 attention defaults

Branch: gemm-q4-f250-neon-kq-default.
The CLI and server now compile with SOC_ATTN_NEON_KQ_DEFAULT=1 and
SOC_ATTN_NEON_VALUE_DEFAULT=0 in soc-attn-defaults.h. With the environment
variables unset (or empty), eligible ARM attention uses direct NEON KQ and the
original FP16 V accumulator. Unsupported architectures/types use the existing
fallbacks. Explicit SOC_ATTN_NEON_KQ=0 disables KQ; SOC_ATTN_NEON_VALUE=1 still
opts into the experimental FP32 V accumulator. These switches do not enable the
FPGA backend or SwiGLU fusion; keep the existing SOC_GEMV/SOC_SWIGLU settings.

Board evidence from the same experimental server:

| Setting | Quality | Decode tok/s | Generated tokens |
| --- | ---: | ---: | ---: |
| KQ=1, V=0 | 41.0% | 7.91 | 1069 |
| KQ=1, V=1 | 39.9% | 8.0 | 1111 |

Validated result:
/soc_final/gemm_board/q4-f250-neon-value.6K6FhG/kq-only-benchmark.qgP119

The new defaults reproduce the KQ-only settings; they do not change arithmetic
or hardware. New binaries still need building and installation. Existing board
binaries do not change when this branch is pushed.

## Build and install

On Mario run `bash soc/build_neon_defaults.sh`. It builds BOTH llama-cli and
llama-server and packages them with checksums, commit/diff provenance, compiled
default information and native ARM correctness executables. Use the existing
F250 co16 overlay. No bitstream build is required.

Stage and verify the package under /tmp as xilinx, then install to a new board
directory as root. Run `python3 check_attn_defaults.py` in that directory. It
checks default/override selection and byte-identical full attention output
between unset flags and explicit KQ=1/V=0, including masked/invalid rows,
split-KV, one/two threads and prefill. The test uses no FPGA.

For inference and benchmarking, remove any inherited experiment overrides:

```bash
unset SOC_ATTN_NEON_KQ SOC_ATTN_NEON_VALUE
```

Keep the same model, single thread, FPGA strict mode, SwiGLU fusion and disabled
profiling as the validated run. Full benchmark commands must point to the new
package's llama-server; copying only the CLI does not update the server.
