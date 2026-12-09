#!/usr/bin/env python3
"""Board A/B: same F250 overlay and binary, early first-tile fill off/on."""
import argparse
import csv
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--full', action='store_true', help='also run benchmark.py once per mode')
args = parser.parse_args()
package = Path(__file__).resolve().parent
bit = package / 'gemm_q4_f250_b64_o8_l16_sg_co16_bw_gemvonly_pf16_attn1.bit'
model = Path(os.environ.get('SOC_BOARD_MODEL',
    '/soc_final/gemm_board/q4-f250-swiglu-board/LFM2-fast-4608.gguf'))
assert os.geteuid() == 0, 'Run as root'
assert bit.is_file() and model.is_file(), 'Missing overlay or model'
subprocess.run(['sha256sum', '-c', 'SHA256SUMS'], cwd=package, check=True)
running = subprocess.run(['pgrep', '-af', '[l]lama-(server|cli)|[b]enchmark.py'],
                         text=True, capture_output=True)
assert running.returncode == 1, 'Stop running llama processes:\n' + running.stdout
from pynq import Overlay, PL, Clocks
khz = int(Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq').read_text())
assert 299000 <= khz <= 301000, f'CPU clock changed: {khz} kHz'
overlay = Overlay(str(bit), download=True)
assert overlay.is_loaded() and PL.bitfile_name == str(bit)
assert 249 < Clocks.fclk0_mhz < 251
assert int(overlay.ip_dict['attention_0']['phys_addr']) == 0xa0010000
assert Path('/sys/class/fpga_manager/fpga0/state').read_text().strip() == 'operating'
print('Overlay:', PL.bitfile_name, 'PL MHz:', Clocks.fclk0_mhz,
      'CPU kHz:', khz, flush=True)

result = Path(tempfile.mkdtemp(prefix='early-prefetch.', dir=package))
prompt = 'Explain how a compiler turns source code into a program. ' * 20
base_env = dict(os.environ)
base_env.update(SOC_GEMV='1', SOC_GEMV_DECODE_ONLY='1', SOC_GEMV_COLUMNWISE='1',
                SOC_GEMV_BACKEND='fpga', SOC_GEMV_STRICT='1', SOC_SWIGLU='1',
                SOC_GEMV_OUTPUT_CACHEABLE='1', SOC_GEMV_VERIFY='0',
                SOC_GEMV_TRACE='0', SOC_GEMV_PROFILE='0', SOC_GEMV_BANDWIDTH='0',
                SOC_GEMV_STATS='1', SOC_ATTN_FPGA='1', SOC_ATTN_FPGA_VERIFY='0',
                SOC_ATTN_NEON_KQ='1', SOC_ATTN_NEON_VALUE='0',
                SOC_ATTN_REGISTER_VALUE='1', SOC_ATTN_REGISTER_KQ='1',
                SOC_ATTN_STAGE_KV='1', SOC_ATTN_PAIR_VALUE='1',
                SOC_ATTN_VECTOR_EXP='0', SOC_LLM_PROFILE='0')
command = ['taskset', '-c', '0', str(package/'llama-cli-attention'),
           '-m', str(model), '-p', prompt, '-n', '48', '-c', '512',
           '-b', '512', '-ub', '8', '-t', '1', '-tb', '1', '-fa', 'on',
           '--temp', '0', '--seed', '1', '--single-turn']

def mean_shape(path, fused, rows, nb):
    with path.open() as file:
        samples = [r for r in csv.DictReader(file)
                   if r['fused'] == str(fused) and r['M'] == str(rows)
                   and r['nb'] == str(nb) and r['rc'] == '0'
                   and r['complete'] == '1'][-32:]
    if not samples:
        return None
    return (len(samples), statistics.mean(int(r['total_ns']) for r in samples)/1e6,
            statistics.mean(int(r['poll_wait_ns']) for r in samples)/1e6)

def mean_prefetch(path, fused, rows, nb):
    with path.open() as file:
        samples = [r for r in csv.DictReader(file)
                   if r['fused'] == str(fused) and r['rows'] == str(rows)
                   and r['nb'] == str(nb)][-32:]
    if not samples:
        return None
    return (sum(int(r['hit']) for r in samples),
            statistics.mean(int(r['fill_ns']) for r in samples)/1e6,
            statistics.mean(int(r['ready_lead_ns']) for r in samples)/1e6)

summary = []
for label, enabled in [('1-off', 0), ('2-on', 1), ('3-on', 1), ('4-off', 0)]:
    run = result / label
    run.mkdir()
    env = base_env.copy()
    env.update(SOC_GEMV_EARLY_PREFETCH=str(enabled),
               SOC_DECODE_PROFILE_PATH=str(run/'jobs.csv'),
               SOC_GEMV_PREFETCH_PROFILE_PATH=str(run/'prefetch.csv'))
    print('Running', label, flush=True)
    with (run/'cli.log').open('w') as log:
        completed = subprocess.run(command, env=env, stdout=log,
                                   stderr=subprocess.STDOUT)
    text = (run/'cli.log').read_text(errors='replace')
    assert completed.returncode == 0, text[-5000:]
    assert re.search(r'CPU fallbacks\s+0\b', text), 'CPU fallback in ' + label
    assert re.search(r'soc_attention: calls=[1-9]', text), 'Attention off in ' + label
    for name, shape in [('fused_ffn', (1, 9216, 32)),
                        ('ffn_down', (0, 1024, 144))]:
        job = mean_shape(run/'jobs.csv', *shape)
        pre = mean_prefetch(run/'prefetch.csv', *shape)
        line = f'{label} {name}: job={job} prefetch={pre}'
        print(line, flush=True)
        summary.append(line)
    if enabled:
        assert 'soc_gemv prefetch: fills=' in text, 'No prefetch fills in ' + label

if args.full:
    for label, enabled in [('full-off', 0), ('full-on', 1)]:
        env = base_env.copy()
        env.update(SOC_GEMV_EARLY_PREFETCH=str(enabled),
                   SOC_BOARD_MODEL=str(model), SOC_BOARD_BIT=str(bit),
                   SOC_BOARD_RESULTS_PREFIX='early-prefetch-' + label)
        env.pop('SOC_DECODE_PROFILE_PATH', None)
        env.pop('SOC_GEMV_PREFETCH_PROFILE_PATH', None)
        print('Running benchmark.py', label, flush=True)
        with (result/(label + '.log')).open('w') as log:
            completed = subprocess.run(['bash', str(package/'run_lfm2_columnwise.sh'), 'full'],
                                       env=env, stdout=log, stderr=subprocess.STDOUT)
        text = (result/(label + '.log')).read_text(errors='replace')
        print('\n'.join(text.splitlines()[-25:]), flush=True)
        assert completed.returncode == 0, label + ' failed; see ' + str(result/(label+'.log'))
        summary.append(label + ': ' + '\n'.join(
            line for line in text.splitlines() if 'decode ' in line and 'tok/s' in line))
(result/'summary.txt').write_text('\n'.join(summary) + '\n')
print('SAVED RESULTS:', result, flush=True)
