#!/usr/bin/env python3
"""Compile the real CPU attention kernel; check profiling does not change outputs."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--cmake', default='cmake')
a = p.parse_args()
with tempfile.TemporaryDirectory(prefix='soc-attn-test-') as directory:
    tmp = Path(directory)
    subprocess.run([a.cmake, '-S', str(ROOT/'soc/tests/attn-profile'), '-B', str(tmp/'build'),
                    '-DCMAKE_BUILD_TYPE=Release'], check=True)
    subprocess.run([a.cmake, '--build', str(tmp/'build'), '-j4'], check=True)
    binary = tmp/'build/bin/test-attn-profile'
    if not binary.exists():
        binary = tmp/'build/test-attn-profile'
    def run(enabled, stride, threads=1, tokens=1, neon=0):
        output = tmp/f'out-{enabled}-{stride}-{threads}-{tokens}.bin'
        log = output.with_suffix('.log')
        env = dict(os.environ, SOC_GEMV='0', SOC_GEMV_TRACE='0', SOC_GEMV_BANDWIDTH='0', SOC_LLM_PROFILE='0', SOC_ATTN_NEON_KQ=str(neon), SOC_ATTN_PROFILE=str(enabled),
                   SOC_ATTN_PROFILE_STRIDE=str(stride), SOC_ATTN_PROFILE_PATH=str(log))
        subprocess.run([str(binary), str(output), str(threads), str(tokens)], env=env, check=True)
        records = [dict(x.split('=', 1) for x in line.split() if '=' in x)
                   for line in log.read_text().splitlines()] if log.exists() else []
        return output.read_bytes(), records
    baseline, records = run(0, 32)
    assert not records
    for stride in (1, 32, 4096):
        actual, records = run(1, stride)
        assert actual == baseline, 'profiling changed attention output'
        assert len(records) == 18
        assert any(int(r['masked_pairs']) for r in records)
        assert any(int(r['invalid_rows']) for r in records)
        for r in records:
            assert int(r['stride']) == stride
            assert int(r['valid_pairs']) + int(r['masked_pairs']) + int(r['invalid_rows']) == int(r['rows'])*int(r['kv_columns'])
            assert int(r['sampled_pairs']) <= int(r['valid_pairs'])
            assert sum(int(r[x]) for x in ('kq_ns', 'softmax_ns', 'value_ns')) <= int(r['wall_ns'])
            if stride == 1:
                assert int(r['sampled_pairs']) == int(r['valid_pairs'])
                assert all(int(r[x]) > 0 for x in ('kq_ns', 'softmax_ns', 'value_ns'))
    for threads, tokens in ((2, 1), (1, 2)):
        off, _ = run(0, 32, threads, tokens)
        on, records = run(1, 32, threads, tokens)
        assert on == off and not records, 'profile must be silent outside single-thread decode'
    dot = binary.with_name('test-neon-kq')
    subprocess.run([str(dot)], check=True)
    import struct
    for threads, tokens in ((1, 1), (2, 1), (1, 2)):
        old, _ = run(0, 32, threads, tokens, 0)
        new, _ = run(0, 32, threads, tokens, 1)
        x = struct.unpack(f'{len(old)//4}f', old)
        y = struct.unpack(f'{len(new)//4}f', new)
        assert all(abs(a-b) <= 2e-5*(1+abs(a)) for a,b in zip(x,y)), 'NEON changed attention beyond tolerance'
        print(f'NEON attention threads={threads} tokens={tokens}: max_abs={max(abs(a-b) for a,b in zip(x,y)):.9g}')
print('PASS: byte-identical outputs on/off; F16/F32 KV, masked/invalid rows, split-KV, strides 1/32/4096; no profiling for prefill or multiple threads')
