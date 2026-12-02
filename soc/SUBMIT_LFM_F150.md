# Submit LFM2-350M Q4 with the F150 accelerator

Candidate branch: `gemm-q4-f150-lfm-submit`.
The diagnostic branch and `gemm-q4-flatten-f150` are preserved.

Model tested on the board:

- `/lab1/LFM2-350M-Q4_0.gguf`
- URL: https://huggingface.co/LiquidAI/LFM2-350M-GGUF/resolve/main/LFM2-350M-Q4_0.gguf
- SHA-256: `8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796`

The user's board hash matches the publisher's file hash. The model has Q4_0
layer matrices and a Q6_K shared embedding/output matrix; the latter remains
on CPU. The short trace recorded 727 FPGA jobs (371 GEMV, 356 GEMM), five CPU
output GEMVs, and no backend fallbacks. The user subsequently reported that
the full benchmark ran; its score, elapsed time and exit status have not yet
been provided in this chat.

Submission defaults: Q4 hardware support enabled on Linux AArch64; offload on,
verification off, full tracing on, aggregate stats on, bandwidth summaries on,
strict backend initialization/job errors on. Explicit environment overrides
still work. Q6_K operations use the normal CPU path even in strict mode.

Full tracing is enabled in the source so the grader's default build/run prints
hook decisions, initialization stages, FPGA submission/completion, CPU routing,
and errors without runtime flags. All SoC diagnostics go to stdout and are
explicitly flushed, including on strict-mode failure, as requested by the TA.
The grader may display only an excerpt of its captured server log. This
diagnostic submission includes logging overhead; the previous performance
benchmark explicitly disabled tracing.

The XRT backend now discovers the UIO map at `0xa0000000` instead of assuming
`uio4`. Grader run 274 aborted before FPGA submission because the hardcoded
UIO4 sysfs path was absent. The next run should print
`event=UIO_SELECTED mode=auto uio=/dev/uioN ...`, followed by XRT initialization
and submission/completion events if those stages succeed. Explicit UIO
overrides still take precedence; leave them unset on the grader. This source
fix requires rebuilt executables, not a new bitstream or model.

The grader also lacks a device-tree binding for the accelerator, so there may
be no matching UIO device at all. The follow-up backend change maps the
`0xa0000000` control window through `/dev/mem` when automatic UIO discovery
finds none. It keeps the same XRT allocator and hardware ABI. On a board with
the UIO binding, it still uses UIO. This direct-map path has passed a simulated
control-register test; grader hardware validation is pending.

The HLS source and register interface are unchanged. Fresh F150 HLS/RTL
co-simulation passed with compute II=1. The user reported a successful fresh
Vivado build with period 6.666 ns, WNS +1.027 ns and WHS +0.010 ns.

The candidate manifest currently hashes the hardware files committed in this
repository. Rehash Mario's fresh files below before packaging. The existing
`deploy/` binaries predate these default changes and must be replaced with
the new build outputs. No hardware rebuild is needed for these software defaults.

## 1. Select the candidate on Mario

Use the existing checkout that contains the freshly rebuilt hardware files:

```bash
cd /misc/scratch/np26753/project/soc-project-fpga-debug
git fetch origin gemm-q4-f150-lfm-submit
git switch gemm-q4-f150-lfm-submit
git status --short -- soc/hw/out submission.json soc/sw/gemv
```

Git automatically tracks the fetched branch on its first switch. Preserve
the locally rebuilt `.bit` and `.hwh`; do not reset them to old artifacts.

Rehash those files in the existing TA-schema manifest (Python 3.6 compatible):

```bash
python3 - <<'PY'
import hashlib
import json
from pathlib import Path

p = Path('submission.json')
data = json.loads(p.read_text())
assert data['model']['sha256'] == '8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796'
stem = 'soc/hw/out/gemm_q4_f150_b64_o8'
for kind, ext in [('bitstream', '.bit'), ('hwh', '.hwh')]:
    filename = stem + ext
    assert data['bitstream'][kind + '_path'] == filename
    data['bitstream'][kind + '_sha256'] = hashlib.sha256(Path(filename).read_bytes()).hexdigest()
p.write_text(json.dumps(data, indent=2) + '\n')
print(json.dumps(data, indent=2))
PY
```

## 2. Check the grader's default cross-build on Mario

Use a new build directory so old CMake flags cannot mask repository defaults:

```bash
mkdir build-grader-lfm-f150
cd build-grader-lfm-f150
/usr/bin/cmake \
  -DCMAKE_TOOLCHAIN_FILE=/home/projects/gerstl/ece382m/ultra96_toolchain.cmake \
  -DBUILD_SHARED_LIBS=OFF ..
make -j 8

grep -E 'GGML_SOC_GEMM_WEIGHT_BITS:|GGML_SOC_GEMV:|GGML_SOC_GEMV_FPGA:|GGML_SOC_GEMV_XRT:' CMakeCache.txt
file bin/llama-cli bin/llama-server
cd ..
```

Expected: weight bits 4, all three backend switches ON, ARM AArch64 binaries,
and a successful build exit. These commands do not use `pipefail` or hide the
build's exit status behind `tee`.

## 3. Check default execution on the board

Transfer the newly built `build-grader-lfm-f150/bin/llama-server` and
`llama-cli` to `/soc_final/gemm_board/lfm-f150-submit/`. Keep the verified
F150 overlay loaded. Run the new server through the harness without custom
SoC environment settings or `--server-args`:

```bash
cd /soc_final/gemm_board/lfm-f150-submit
chmod +x llama-cli llama-server
source /etc/profile.d/xrt_setup.sh
env -u SOC_GEMV -u SOC_GEMV_BACKEND -u SOC_GEMV_TRACE \
  -u SOC_GEMV_STATS -u SOC_GEMV_BANDWIDTH -u SOC_GEMV_VERIFY \
  -u SOC_GEMV_STRICT -u SOC_GEMV_LOCK_FILE \
  -u SOC_GEMV_UIO_DEVICE -u SOC_GEMV_UIO_SYSFS \
  python3 /lab1/llama-bench/benchmark.py \
    --llama-server "$PWD/llama-server" \
    --model /lab1/LFM2-350M-Q4_0.gguf \
    --threads 1 --item-timeout 600 --boot-timeout 600 \
    --n-hellaswag 1 --n-arc 0 --n-ifeval 0 --n-probs 20 \
    --report --out "$PWD/lfm-default-smoke.json"
echo "Smoke exit: $?"
```

Do this with no other llama server running. This checks default execution;
the earlier full benchmark explicitly used `-b 512 -ub 8`, while the source's
default batch sizes are 2048/512. Do not assume their performance is identical.
Do not describe the default smoke test as a full benchmark pass. For a full
default-workload check, omit all four `--n-*` limits and change the output name.

## 4. Package and commit on Mario

After the default build/run checks succeed:

```bash
cd /misc/scratch/np26753/project/soc-project-fpga-debug
install -m 0644 soc/hw/out/gemm_q4_f150_b64_o8.bit deploy/
install -m 0644 soc/hw/out/gemm_q4_f150_b64_o8.hwh deploy/
install -m 0755 build-grader-lfm-f150/bin/llama-cli deploy/
install -m 0755 build-grader-lfm-f150/bin/llama-server deploy/

git add -f submission.json \
  soc/hw/out/gemm_q4_f150_b64_o8.bit \
  soc/hw/out/gemm_q4_f150_b64_o8.hwh \
  deploy/gemm_q4_f150_b64_o8.bit \
  deploy/gemm_q4_f150_b64_o8.hwh \
  deploy/llama-cli deploy/llama-server
git diff --cached --stat
git commit -m "submission: package tested LFM Q4 F150 artifacts"
git push -u origin gemm-q4-f150-lfm-submit
```

The grader rebuilds the submitted source; packaging binaries alone does not
change the defaults of that build. This branch includes the source changes.

## 5. Publish the selected snapshot to Classroom main

Confirm the `classroom` remote is the course repository. If it is absent, add
it using the URL below. Do not replace an existing remote without inspecting it.

```bash
git remote -v
```

Expected Classroom URL:
`https://github.com/ECE382M-20/ece382m-20-fa26-project-group-17.git`

If absent:

```bash
git remote add classroom https://github.com/ECE382M-20/ece382m-20-fa26-project-group-17.git
```

Create a fresh worktree based on the current Classroom main. The restore
deliberately makes its tracked tree match the selected candidate, including
removing Classroom-only tracked files; its parent preserves Classroom history.
Use this dedicated worktree, not a directory containing unrelated local work.

```bash
git fetch classroom main
git worktree add -b submit-lfm-q4-f150 \
  /misc/scratch/np26753/project/soc-project-submit-lfm-q4-f150 \
  classroom/main
cd /misc/scratch/np26753/project/soc-project-submit-lfm-q4-f150

git restore --source=gemm-q4-f150-lfm-submit --staged --worktree -- .
git diff --cached --exit-code gemm-q4-f150-lfm-submit -- .
git diff --cached --stat
git commit -m "Submit LFM2-350M Q4 with F150 FPGA acceleration"
git diff --exit-code gemm-q4-f150-lfm-submit HEAD -- .
```

Both comparisons must return zero with no differences. Then publish with a
normal, non-forced push:

```bash
git push classroom HEAD:main
git fetch classroom main
git rev-parse HEAD
git rev-parse classroom/main
git ls-remote classroom refs/heads/main
```

All three commit hashes must match. A non-fast-forward rejection means another
submission arrived; fetch and inspect it instead of forcing the push. Preserve
the candidate's exact tree when resolving that case.
