#!/usr/bin/env bash
# Usage: bash lfm_lab1.sh SERVER MODEL COURSE_ARCHIVE NEW_RESULTS_DIR FA K_TYPE
set -euo pipefail
if [[ $# != 6 ]]; then
    echo "usage: $0 SERVER MODEL COURSE_ARCHIVE NEW_RESULTS_DIR FA K_TYPE" >&2
    exit 2
fi
export LFM_SERVER="$(realpath "$1")"
model="$(realpath "$2")"
archive="$(realpath "$3")"
mkdir "$4"  # Require a fresh directory to keep runs and scores separate.
run="$(realpath "$4")"
export LFM_FA="$5" LFM_K="$6" LFM_RUN="$run" SOC_GEMV=0
[[ -x "$LFM_SERVER" && -r "$model" && -r "$archive" ]]
tar -xzf "$archive" -C "$run"
mapfile -t scripts < <(find "$run" -name benchmark.py -type f)
if [[ ${#scripts[@]} != 1 ]]; then
    echo "expected one course benchmark.py under $run" >&2
    exit 1
fi
# The lab harness owns model, port, context, prompt and sampler arguments.
# Append only our controlled settings, even if the harness passes defaults.
cat > "$run/llama-server" <<'WRAPPER'
#!/usr/bin/env bash
echo "FA=$LFM_FA K=$LFM_K V=f16 threads=${LFM_THREADS:-1} server=$LFM_SERVER" >> "$LFM_RUN/settings.log"
exec "$LFM_SERVER" "$@" -fa "$LFM_FA" -ctk "$LFM_K" -ctv f16 -t "${LFM_THREADS:-1}" -tb "${LFM_THREADS:-1}" 2> >(tee -a "$LFM_RUN/server.log" >&2)
WRAPPER
chmod +x "$run/llama-server"
cd "$(dirname "${scripts[0]}")"
python3 -u benchmark.py --llama-server "$run/llama-server" --model "$model" 2>&1 | tee "$run/score.log"
