# F250 decode output bursts

Branch: `gemm-q4-f250-burst-write`.
Base: `35a9f58a8` (F250 compute-order hardware and NEON KQ default software).

The baseline output writer submits one word per request. This experiment buffers
one group of 16 decode row packets, then uses an unconditional consecutive-address
write loop. Full groups produce 16 output words for ordinary GEMV or 8 words for
fused gate/up + SwiGLU. A tail writes only its real outputs. The writer drains all
padded and discarded gate packets. If invalid scales suppress an output, a masked
fallback preserves the old no-write behavior at that output address.

The new source is intended to infer multiword AXI writes; host tests cannot prove
burst inference. Inspect the generated request length for `write_decode_burst`
before routing. The masked error path may still issue one-word requests.

Arithmetic, weight packing, register offsets and software ABI are unchanged.
N>1 retains the existing indexed writer. The normal output storage is at most
16 floats and 16 validity flags, plus control. Actual resources and timing require
HLS and implementation. The existing compute-order CLI/server can use the new
overlay, so an ARM rebuild is not required for a matched board comparison.

Artifact stem: `gemm_q4_f250_b64_o8_l16_sg_co16_bw`.
Do not overwrite the working `_co16` artifacts.

## Host validation

```bash
bash soc/tests/run_compute_order.sh
```

The writer test compares every output byte against the old indexed-write
semantics for full/partial groups, fused/ordinary outputs, invalid packets and
the N>1 path, with address/undefined-behavior sanitizers. The existing Q4/16,
Q4/8, Q8/8, cache/repacker and HAL tests also run. The HLS testbench includes
8-word fused groups, multi-group decode, partial tails and 144-block rows.
Host-only coverage includes the real fused shape M=9216, nb=32, N=1.

## Mario synthesis and inspection

After loading Vitis HLS 2022.2, use bash:

```bash
set -o pipefail
python3 -u soc/hw/gemm/sweep_q4.py --mhz 250 --lanes 16 2>&1 | tee burst-write-synth.log
SWEEP_STATUS=${PIPESTATUS[0]}
echo "Sweep exit: $SWEEP_STATUS"
```

If the sweep passes, inspect the writer RTL from that exact snapshot:

```bash
R="$(sed -n 's/^Results: //p' burst-write-synth.log | tail -1)"
V="$R/soc/hw/hls_work/gemm/q4_f250_b64_o8_l16_sg_co16_bw/solution/syn/verilog"
test -d "$V" || { echo "Missing generated RTL: $V"; exit 1; }
grep -nE 'assign .*AWLEN|[.]I_AWLEN[(]' "$V"/*write_decode*.v
```

The HLS internal request length is a word count, distinct from external AXI's
eight-bit AWLEN encoding. A fixed internal length of one on the normal burst
path rejects this experiment. A variable request length needs inspection of its
source and/or co-simulation transactions; its existence alone does not prove an
8-word transfer. The 250 MHz compute/load/SwiGLU checks remain required.

## Implementation after confirming burst inference

Load both Vitis HLS and Vivado 2022.2, then:

```bash
set -o pipefail
bash soc/build_burst_write_250.sh 2>&1 | tee burst-write-build.log
BUILD_STATUS=${PIPESTATUS[0]}
echo "Build exit: $BUILD_STATUS"
```

This runs RTL co-simulation and route in a fresh snapshot, and prints the new
bit/HWH/XSA paths. Board validation must compare decode with the same model,
binary, one CPU core at 300 MHz, CPU affinity, prompt and logging settings.
No performance gain is claimed until that comparison; output traffic may already
be hidden by dot-product computation.
