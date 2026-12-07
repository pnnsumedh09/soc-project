#!/usr/bin/env python3
"""Exercise real XRT adapter/HAL timing boundaries with mocked device operations."""
import argparse
import csv
import sys
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--graph-binary', type=Path)
args = parser.parse_args()
with tempfile.TemporaryDirectory(prefix='soc-decode-phases-') as temp:
    binary = str(Path(temp) / 'test')
    command = [os.environ.get('CC', 'cc'), '-std=c11', '-O1', '-g',
               '-Wall', '-Wextra', '-Werror', '-fsanitize=address,undefined',
               '-fno-omit-frame-pointer', '-DSOC_GEMM_WEIGHT_BITS=4',
               '-I', 'soc/sw/gemv', '-I', 'soc/sw/repack', '-I', 'soc/sw/hal2',
               '-I', 'soc/third_party/xrt/include/xrt',
               'soc/tests/test_decode_phases.c', 'soc/sw/hal2/soc_gemv_hal.c',
               'soc/sw/gemv/soc_trace.c', '-lpthread', '-ldl', '-o', binary]
    subprocess.check_call(command, cwd=ROOT)
    env = dict(os.environ, SOC_GEMV_TRACE='0', SOC_GEMV_PROFILE='0', SOC_GEMV_BANDWIDTH='0')
    env.pop('SOC_DECODE_PROFILE_PATH', None)
    subprocess.check_call([binary], env=env)
    path = Path(temp) / 'jobs.csv'
    subprocess.check_call([binary], env=dict(env, SOC_DECODE_PROFILE_PATH=str(path)))
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == 4 and all(r['N'] == '1' for r in rows)
    assert [r['seq'] for r in rows] == ['1', '2', '3', '4']
    assert [r['complete'] for r in rows] == ['1', '1', '0', '0']
    assert rows[1]['fused'] == '1' and rows[0]['name'] == 'test_weight'
    for r in rows[:2]:
        phases = [int(v) for k, v in r.items() if k.endswith('_ns') and k != 'total_ns']
        assert min(phases) >= 0 and sum(phases) == int(r['total_ns'])
        assert int(r['quantize_ns']) >= 2000000
        assert int(r['activation_sync_ns']) >= 1000000
        assert int(r['output_sync_ns']) >= 2000000
        assert int(r['poll_wait_ns']) >= 3000000 and r['polls'] == '1'
    assert int(rows[1]['output_prepare_ns']) >= 1000000
    assert rows[2]['rc'] == '-1' and rows[2]['poll_wait_ns'] == '-1'
    clean = Path(temp) / 'successful.csv'
    with clean.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows[:2])
    subprocess.check_call([sys.executable, str(ROOT/'soc/tools/summarize_decode_phases.py'),
                           str(clean), '--drop', '0'])
    rejected = subprocess.run([sys.executable, str(ROOT/'soc/tools/summarize_decode_phases.py'),
                               str(path), '--drop', '0'], capture_output=True)
    assert rejected.returncode != 0
    if args.graph_binary:
        graph_env = dict(env, SOC_GEMV='1', SOC_GEMV_BACKEND='emul', SOC_GEMV_STRICT='1',
                         SOC_SWIGLU='1', SOC_GEMV_VERIFY='0', SOC_GEMV_STATS='0', SOC_LLM_PROFILE='0')
        off = Path(temp)/'off.bin'
        on = Path(temp)/'on.bin'
        hooks = Path(temp)/'hooks.csv'
        subprocess.check_call([str(args.graph_binary), str(off)], env=graph_env)
        subprocess.check_call([str(args.graph_binary), str(on)],
                              env=dict(graph_env, SOC_DECODE_PROFILE_PATH=str(hooks)))
        assert off.read_bytes() == on.read_bytes(), 'Profiling changed GGML output'
        with hooks.open() as stream:
            hook_rows = list(csv.DictReader(stream))
        assert len(hook_rows) == 2
        assert [r['fused'] for r in hook_rows] == ['0', '1']
        for r in hook_rows:
            assert int(r['quantize_ns']) >= 0 and int(r['cache_lookup_ns']) >= 0
            assert r['complete'] == '0'  # Emulation has no FPGA/HAL measurements.
        print('GGML decode hooks PASS: ordinary/fused, N=1 filter, bit-identical outputs on/off')
print('decode phases PASS: N=1 filter, phase accounting, measured delays, failures, disabled mode')
