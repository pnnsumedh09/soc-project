#!/usr/bin/env python3
"""Measure optimized attention passes, retaining cached output in both modes."""
import collections
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile
import time

INSTALL = Path(__file__).resolve().parent
MODEL = Path('/soc_final/gemm_board/q4-f250-swiglu-board/LFM2-fast-4608.gguf')


def records(path, marker):
    if not path.exists():
        return []
    return [dict(part.split('=', 1) for part in line.split() if '=' in part)
            for line in path.read_text(errors='replace').splitlines() if marker in line]


def summarize(out):
    lines = []
    graphs = [r for r in records(out/'layers.log', 'event=GRAPH ')
              if r.get('phase') == 'decode' and r.get('completed') == '1'][-32:]
    assert len(graphs) == 32, 'Expected 32 completed decode graphs'
    ids = {r['graph'] for r in graphs}
    lines.append(out.name + ': mean of last 32 decode graphs')
    for key in ('wall_ms', 'cpu_host_ms', 'fpga_host_ms'):
        lines.append(f'  {key}: {statistics.mean(float(r[key]) for r in graphs):.3f} ms')
    nodes = [r for r in records(out/'layers.log', 'event=NODE ')
             if r['graph'] in ids and r['site'] == 'cpu']
    totals = collections.defaultdict(float)
    for r in nodes:
        totals[r['op']] += float(r['wall_ms']) / len(graphs)
    assert totals, 'No CPU node measurements'
    lines.append('  CPU operations, ms per decode graph:')
    for op, ms in sorted(totals.items(), key=lambda p: p[1], reverse=True)[:12]:
        lines.append(f'    {op:24s} {ms:9.3f}')
    stages = collections.defaultdict(float)
    for record in records(out/'layers.log', 'event=STAGE '):
        if record['graph'] in ids:
            stages[record['stage']] += float(record['fpga_host_ms']) / len(graphs)
    lines.append('  FPGA-host stages, ms per decode graph (includes host work):')
    for stage, ms in sorted(stages.items(), key=lambda p: p[1], reverse=True):
        if ms > 0:
            lines.append(f'    {stage:28s} {ms:9.3f}')
    return '\n'.join(lines)


def summarize_passes(out, enabled):
    phases = ('prepare', 'key_stage', 'kq', 'softmax_stage', 'value', 'normalize')
    all_passes = records(out/'passes.log', 'event=ATTN_PASSES ')
    if not enabled:
        assert not all_passes, 'Pass timers must be disabled in control'
        return ''
    graphs = [r for r in records(out/'layers.log', 'event=GRAPH ')
              if r.get('phase') == 'decode' and r.get('completed') == '1'][-32:]
    ids = {r['graph'] for r in graphs}
    nodes = [r for r in records(out/'layers.log', 'event=NODE ')
             if r['graph'] in ids and r['op'] == 'FLASH_ATTN_EXT' and r['site'] == 'cpu']
    assert nodes and len(all_passes) >= len(nodes), 'Missing attention pass samples'
    samples = all_passes[-len(nodes):]
    assert [s['name'] for s in samples] == [n['name'] for n in nodes], 'Attention sample alignment failed'
    for sample in samples:
        assert sum(int(sample[p+'_ns']) for p in phases) == int(sample['window_ns'])
    lines = [f'\n  Optimized attention pass samples: {len(samples)} across {len(graphs)} graphs',
             '  Phase                         ms/graph    ms/attention-call']
    for phase in phases + ('window', 'outside', 'reduction', 'call'):
        total_ms = sum(int(s[phase+'_ns']) for s in samples)/1e6
        lines.append(f'  {phase:28s} {total_ms/len(graphs):9.3f} {total_ms/len(samples):17.3f}')
    lines.append('  outside includes setup, chunk overhead and reduction; reduction is a subset, not additive.')
    lines.append('  Whole-pass timers include timer cost; call excludes final log write.')
    lines.append('  softmax_stage includes repeated mask/row checks, scalar exp, denominator and V-step staging.')
    return '\n'.join(lines)


def main():
    from pynq import PL, Clocks
    assert os.geteuid() == 0, 'Run as root'
    binary = INSTALL/'llama-cli-attn-passes'
    assert binary.is_file() and MODEL.is_file(), 'Missing accepted binary/model'
    assert PL.bitfile_name and PL.bitfile_name.endswith('_co16_bw.bit'), 'Expected already-loaded burst-write overlay'
    assert 249 < Clocks.fclk0_mhz < 251, 'Expected F250 PL clock'
    running = subprocess.run(['pgrep', '-af', '[l]lama-(server|cli)'], capture_output=True, text=True)
    assert running.returncode == 1, 'Stop existing llama processes before this test:\n' + running.stdout
    freq = Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq')
    assert 299000 <= int(freq.read_text()) <= 301000, 'Expected CPU at 300 MHz'
    run = Path(tempfile.mkdtemp(prefix='attn-passes.', dir='/dev/shm'))
    saved = INSTALL/run.name
    summary = [f'Overlay: {PL.bitfile_name}; PL MHz: {Clocks.fclk0_mhz}',
               'One CPU core at 300 MHz; cached output ON, NEON KQ ON, register V/KQ ON, flash attention ON.']
    print('Working results:', run, flush=True)
    try:
        print('Running bit-identical attention checks first...', flush=True)
        with (run/'unit-check.log').open('w') as log:
            result = subprocess.run(['taskset', '-c', '0', 'python3', str(INSTALL/'check_attn_passes.py')],
                                    stdout=log, stderr=subprocess.STDOUT)
        check = (run/'unit-check.log').read_text(errors='replace')
        print(check, flush=True)
        assert result.returncode == 0, 'Bit-identical checks failed; stopping before timing'
        for index, enabled in enumerate((0, 1, 1, 0), 1):
            out = run/f'{index}-passes-{enabled}'
            out.mkdir()
            env = dict(os.environ)
            env.pop('SOC_DECODE_PROFILE_PATH', None)
            env.update(SOC_GEMV='1', SOC_GEMV_BACKEND='fpga', SOC_GEMV_STRICT='1',
                       SOC_SWIGLU='1', SOC_GEMV_OUTPUT_CACHEABLE='1', SOC_GEMV_VERIFY='0',
                       SOC_GEMV_STATS='1', SOC_GEMV_TRACE='0', SOC_GEMV_PROFILE='0', SOC_GEMV_BANDWIDTH='0',
                       SOC_LLM_PROFILE='1', SOC_LLM_PROFILE_NODES='1', SOC_LLM_PROFILE_PATH=str(out/'layers.log'),
                       SOC_ATTN_PROFILE='0', SOC_ATTN_REGISTER_VALUE='1', SOC_ATTN_REGISTER_KQ='1', SOC_ATTN_VECTOR_EXP='0', SOC_ATTN_PASS_PROFILE=str(enabled), SOC_ATTN_PASS_PATH=str(out/'passes.log'),
                       SOC_ATTN_PROFILE_PATH=str(out/'attention.log'), SOC_ATTN_NEON_KQ='1', SOC_ATTN_NEON_VALUE='0')
            command = ['taskset', '-c', '0', str(binary), '-m', str(MODEL),
                       '-p', 'Explain how a compiler turns source code into a program. ' * 20,
                       '-n', '48', '-c', '512', '-b', '512', '-ub', '8', '-t', '1', '-tb', '1',
                       '-fa', 'on', '--temp', '0', '--seed', '1', '--single-turn', '--perf']
            assert 299000 <= int(freq.read_text()) <= 301000, 'CPU frequency changed'
            print('Running', out.name, '(inner timers disabled in both modes)', flush=True)
            start = time.monotonic()
            with (out/'cli.log').open('w') as log:
                with subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT) as proc:
                    while True:
                        try:
                            proc.wait(timeout=30)
                            break
                        except subprocess.TimeoutExpired:
                            print(f'  Still running: {time.monotonic()-start:.0f} s; {out}/cli.log', flush=True)
            text = (out/'cli.log').read_text(errors='replace')
            assert proc.returncode == 0, text[-5000:]
            assert 299000 <= int(freq.read_text()) <= 301000, 'CPU frequency changed'
            assert 'output_cacheable=1' in text, 'Cached output not selected'
            assert re.search(r'CPU fallbacks\s+0\b', text), 'CPU fallbacks detected'
            assert re.search(r'fused SwiGLU\s+decode\s+[1-9]', text), 'Missing fusion'
            selected = 'approximate NEON exp with sequential softmax updates selected' in text
            assert 'register V64 with per-update FP16 rounding selected' in text, 'Register V must stay enabled'
            assert 'register KQ64 with original reduction order selected' in text, 'Register KQ must stay enabled'
            assert not selected, 'Vector exp must remain disabled'
            assert not records(out/'attention.log', 'event=ATTENTION '), 'Inner timers must be disabled'
            report = summarize(out) + summarize_passes(out, bool(enabled))
            summary.append(report)
            print(report, flush=True)

        summary.append('Same binary and settings; only SOC_ATTN_PASS_PROFILE differs. These are profiled decode graphs, not benchmark.py throughput.')
    finally:
        (run/'summary.txt').write_text('\n\n'.join(summary)+'\n')
        shutil.copytree(run, saved)
        print('SAVED RESULTS:', saved, flush=True)


if __name__ == '__main__':
    main()
