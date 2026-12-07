#!/usr/bin/env python3
"""Board A/B for paired query-head V accumulation with FP16 rounding."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from run_attn_passes import MODEL, records, summarize

INSTALL = Path(__file__).resolve().parent


def main():
    from pynq import PL, Clocks
    assert os.geteuid() == 0, 'Run as root'
    binary = INSTALL / 'llama-cli-attn-vpair'
    assert binary.is_file() and MODEL.is_file(), 'Missing binary or comparison model'
    assert PL.bitfile_name and PL.bitfile_name.endswith('_co16_bw.bit'), 'Expected F250 co16_bw overlay'
    assert 249 < Clocks.fclk0_mhz < 251, 'Expected 250 MHz PL clock'
    active = subprocess.run(['pgrep', '-af', '[l]lama-(server|cli)'], capture_output=True, text=True)
    assert active.returncode == 1, 'Stop other llama processes:\n' + active.stdout
    freq = Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq')
    assert 299000 <= int(freq.read_text()) <= 301000, 'Expected 300 MHz CPU clock'
    run = Path(tempfile.mkdtemp(prefix='attn-vpair.', dir='/dev/shm'))
    saved = INSTALL / run.name
    summary = [f'Overlay: {PL.bitfile_name}; PL MHz: {Clocks.fclk0_mhz}',
               'One CPU core at 300 MHz; same binary, model, prompt and FPGA settings.']
    print('Working results:', run, flush=True)
    try:
        with (run / 'unit-check.log').open('w') as log:
            check = subprocess.run(['taskset', '-c', '0', str(INSTALL / 'test-paired-value')],
                                   stdout=log, stderr=subprocess.STDOUT)
        print((run / 'unit-check.log').read_text(errors='replace'), flush=True)
        assert check.returncode == 0, 'V kernel bit-identical check failed; stopping before timing'
        with (run / 'attention-check.log').open('w') as log:
            check = subprocess.run(['taskset', '-c', '0', 'python3', str(INSTALL / 'check_attn_vpair.py')],
                                   stdout=log, stderr=subprocess.STDOUT)
        print((run / 'attention-check.log').read_text(errors='replace'), flush=True)
        assert check.returncode == 0, 'Attention bit-identical check failed; stopping before timing'

        for index, enabled in enumerate((0, 1, 1, 0), 1):
            out = run / f'{index}-pair-{enabled}'
            out.mkdir()
            env = dict(os.environ)
            env.pop('SOC_DECODE_PROFILE_PATH', None)
            env.update(SOC_GEMV='1', SOC_GEMV_BACKEND='fpga', SOC_GEMV_STRICT='1',
                       SOC_SWIGLU='1', SOC_GEMV_OUTPUT_CACHEABLE='1', SOC_GEMV_VERIFY='0',
                       SOC_GEMV_STATS='1', SOC_GEMV_TRACE='0', SOC_GEMV_PROFILE='0',
                       SOC_GEMV_BANDWIDTH='0', SOC_LLM_PROFILE='1', SOC_LLM_PROFILE_NODES='1',
                       SOC_LLM_PROFILE_PATH=str(out / 'layers.log'), SOC_ATTN_PROFILE='0',
                       SOC_ATTN_NEON_KQ='1', SOC_ATTN_NEON_VALUE='0',
                       SOC_ATTN_REGISTER_VALUE='1', SOC_ATTN_REGISTER_KQ='1',
                       SOC_ATTN_VECTOR_EXP='0', SOC_ATTN_PASS_PROFILE='0',
                       SOC_ATTN_STAGE_KV='1', SOC_ATTN_PAIR_VALUE=str(enabled))
            command = ['taskset', '-c', '0', str(binary), '-m', str(MODEL),
                       '-p', 'Explain how a compiler turns source code into a program. ' * 20,
                       '-n', '48', '-c', '512', '-b', '512', '-ub', '8', '-t', '1', '-tb', '1',
                       '-fa', 'on', '--temp', '0', '--seed', '1', '--single-turn', '--perf']
            assert 299000 <= int(freq.read_text()) <= 301000, 'CPU frequency changed'
            print('Running', out.name, flush=True)
            start = time.monotonic()
            with (out / 'cli.log').open('w') as log:
                with subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT) as proc:
                    while True:
                        try:
                            proc.wait(timeout=30)
                            break
                        except subprocess.TimeoutExpired:
                            print(f'  Still running: {time.monotonic() - start:.0f} s; {out}/cli.log', flush=True)
            log_text = (out / 'cli.log').read_text(errors='replace')
            assert proc.returncode == 0, log_text[-5000:]
            assert 299000 <= int(freq.read_text()) <= 301000, 'CPU frequency changed'
            assert 'output_cacheable=1' in log_text, 'Cached output not selected'
            assert re.search(r'CPU fallbacks\s+0\b', log_text), 'CPU fallback detected'
            assert re.search(r'fused SwiGLU\s+decode\s+[1-9]', log_text), 'Missing fusion'
            assert 'register V64 with per-update FP16 rounding selected' in log_text
            assert 'register KQ64 with original reduction order selected' in log_text
            assert ('paired V64 selected' in log_text) == bool(enabled), 'Paired V selection mismatch'
            assert not records(out / 'layers.log', 'event=ATTN_PASSES '), 'Inner pass profiling must be off'
            report = summarize(out)
            summary.append(report)
            print(report, flush=True)
        summary.append('These are profiled decode graphs, not benchmark.py throughput.')
    finally:
        (run / 'summary.txt').write_text('\n\n'.join(summary) + '\n')
        shutil.copytree(run, saved)
        print('SAVED RESULTS:', saved, flush=True)


if __name__ == '__main__':
    main()
