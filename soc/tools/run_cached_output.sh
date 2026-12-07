#!/usr/bin/env bash
# Run as root on the board with the F250 burst-write overlay already loaded.
set -euo pipefail
PACKAGE="$(cd "$(dirname "$0")" && pwd)"
if [ -f /etc/profile.d/xrt_setup.sh ]; then . /etc/profile.d/xrt_setup.sh; fi
python3 - "$PACKAGE" <<'PY'
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pynq import PL, Clocks

package = Path(sys.argv[1])
binary = package / 'llama-cli-cached-output'
model = Path('/soc_final/gemm_board/q4-f250-swiglu-board/LFM2-fast-4608.gguf')
assert os.geteuid() == 0, 'Run as root'
assert binary.is_file() and model.is_file(), 'Missing binary or model'
assert PL.bitfile_name and PL.bitfile_name.endswith('_co16_bw.bit'), 'Load the burst-write overlay first'
assert 249 < Clocks.fclk0_mhz < 251
running = subprocess.run(['pgrep', '-af', '[l]lama-(server|cli)'], capture_output=True, text=True)
assert running.returncode == 1, 'Stop running llama processes:\n' + running.stdout
run = Path(tempfile.mkdtemp(prefix='cached-output.', dir='/dev/shm'))
saved = package / run.name
prompt = 'Explain how a compiler turns source code into a program. ' * 20
summary = []

def report(text):
    print(text, flush=True)
    summary.append(text)

def graphs(path):
    rows = [dict(token.split('=', 1) for token in line.split() if '=' in token)
            for line in path.read_text().splitlines() if 'event=GRAPH ' in line]
    return [r for r in rows if r.get('phase') == 'decode' and r.get('completed') == '1'][-32:]

try:
    report(f'Overlay: {PL.bitfile_name}; PL MHz: {Clocks.fclk0_mhz}')
    report('Same binary, model, one core, CPU 300 MHz, KQ on, original V, flash attention on.')
    for label, cached, verify in [('0-verify', True, True), ('1-default', False, False),
                                  ('2-cached', True, False), ('3-cached', True, False),
                                  ('4-default', False, False)]:
        freq = Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq')
        assert freq.exists(), 'Cannot verify CPU frequency'
        khz = int(freq.read_text())
        assert 299000 <= khz <= 301000, f'CPU frequency is {khz} kHz'
        out = run / label
        out.mkdir()
        env = dict(os.environ)
        env.pop('SOC_DECODE_PROFILE_PATH', None)
        env.update(SOC_GEMV='1', SOC_GEMV_BACKEND='fpga', SOC_GEMV_STRICT='1', SOC_SWIGLU='1',
                   SOC_GEMV_TRACE='0', SOC_GEMV_PROFILE='0', SOC_GEMV_BANDWIDTH='0',
                   SOC_GEMV_OUTPUT_CACHEABLE=str(int(cached)), SOC_GEMV_VERIFY=str(int(verify)), SOC_GEMV_STATS='1', SOC_ATTN_PROFILE='0',
                   SOC_ATTN_NEON_KQ='1', SOC_ATTN_NEON_VALUE='0',
                   SOC_LLM_PROFILE='1', SOC_LLM_PROFILE_NODES='0',
                   SOC_LLM_PROFILE_PATH=str(out/'layers.log'))
        if not verify:
            env['SOC_DECODE_PROFILE_PATH'] = str(out/'jobs.csv')
        command = ['taskset', '-c', '0', str(binary), '-m', str(model), '-p', 'The capital of France is' if verify else prompt,
                   '-n', '4' if verify else '48', '-c', '512', '-b', '512', '-ub', '8', '-t', '1', '-tb', '1',
                   '-fa', 'on', '--temp', '0', '--seed', '1', '--single-turn', '--perf']
        report('Running ' + label)
        started = time.monotonic()
        with (out/'cli.log').open('w') as log:
            with subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT) as result:
                while True:
                    try:
                        result.wait(timeout=30)
                        break
                    except subprocess.TimeoutExpired:
                        print(f'{label}: still running ({time.monotonic()-started:.0f} s); log {out}/cli.log', flush=True)
        report(f'{label}: elapsed {time.monotonic()-started:.3f} s; exit {result.returncode}')
        assert 299000 <= int(freq.read_text()) <= 301000, 'CPU frequency changed'
        text = (out/'cli.log').read_text(errors='replace')
        assert result.returncode == 0, text[-5000:]
        assert re.search(r'CPU fallbacks\s+0\b', text), 'Nonzero CPU fallbacks'
        assert re.search(r'fused SwiGLU\s+decode\s+[1-9]', text), 'Missing fusion'
        assert f'output_cacheable={int(cached)}' in text, 'Cache setting not confirmed'
        if cached:
            assert 'requested_flags=0x1000000 reported_flags=0x1000000' in text, 'Cache flag not reported'
        if verify:
            assert not re.search(r'WARNING verify|verification failed|VERIFY_ERROR', text), text[-5000:]
            assert re.search(r'verify\s+[1-9][0-9]* GEMVs', text), 'No ordinary verification'
            assert re.search(r'fused SwiGLU.*verified\s+[1-9]', text), 'No fused verification'
            report('Cached-output reference verification passed; continuing with verification disabled.')
            continue
        rows = graphs(out/'layers.log')
        assert len(rows) == 32, 'Insufficient decode graphs'
        report(label + f': {len(rows)} graphs; ' + ' '.join(
            f'{key}={statistics.mean(float(r[key]) for r in rows):.3f}'
            for key in ('wall_ms', 'cpu_host_ms', 'fpga_host_ms')))
        result = subprocess.run([sys.executable, str(package/'summarize_decode_phases.py'),
                                 str(out/'jobs.csv')], capture_output=True, text=True)
        report(result.stdout)
        assert result.returncode == 0, result.stderr
    comparison = subprocess.run([sys.executable, str(package/'summarize_cached_output.py'), str(run)],
                                capture_output=True, text=True)
    report(comparison.stdout)
    assert comparison.returncode == 0, comparison.stderr
    report('Both modes use identical profiling. Keep default mode until correctness and net decode gains are confirmed.')
finally:
    (run/'summary.txt').write_text('\n'.join(summary) + '\n')
    shutil.copytree(run, saved)
    print('SAVED RESULTS:', saved, flush=True)
PY
