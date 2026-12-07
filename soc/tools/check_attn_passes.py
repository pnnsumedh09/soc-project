#!/usr/bin/env python3
"""Require bit-identical attention with whole-pass profiling off/on."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--bin-dir', type=Path, default=Path(__file__).resolve().parent)
a = p.parse_args()
phases = ('prepare', 'key_stage', 'kq', 'softmax_stage', 'value', 'normalize')
with tempfile.TemporaryDirectory(prefix='attn-passes-check-') as tmp:
    for dim,tokens,threads,extra in ((64,1,1,0),(64,1,1,1),(64,1,1,2),(128,1,1,0),(64,2,1,0),(64,1,2,0)):
        outputs = []
        for enabled in (0,1):
            dest = Path(tmp)/f'{enabled}.bin'
            log = Path(tmp)/'passes.log'
            if log.exists(): log.unlink()
            env = dict(os.environ, SOC_GEMV='0', SOC_GEMV_TRACE='0', SOC_GEMV_BANDWIDTH='0',
                       SOC_LLM_PROFILE='0', SOC_ATTN_PROFILE='0', SOC_ATTN_NEON_KQ='1',
                       SOC_ATTN_NEON_VALUE='0', SOC_ATTN_REGISTER_VALUE='1', SOC_ATTN_REGISTER_KQ='1',
                       SOC_ATTN_VECTOR_EXP='0', SOC_ATTN_PASS_PROFILE=str(enabled), SOC_ATTN_PASS_PATH=str(log),
                       SOC_TEST_VALUE_REFERENCE='0', SOC_TEST_HEAD_DIM=str(dim), SOC_TEST_ATTN_EXTRA=str(extra))
            result = subprocess.run([str(a.bin_dir/'test-attn-profile'),str(dest),str(threads),str(tokens)],
                                    env=env, capture_output=True, text=True)
            assert result.returncode == 0, result.stdout + result.stderr
            outputs.append(dest.read_bytes())
            records = [dict(part.split('=',1) for part in line.split() if '=' in part)
                       for line in log.read_text().splitlines()] if log.exists() else []
            expected = (12 if extra == 2 else 9) if enabled and dim == 64 and tokens == threads == 1 else 0
            assert len(records) == expected, f'Pass records {len(records)} != {expected}'
            for record in records:
                assert record['name'] == 'test.attention' and record['rows'] == '8'
                assert sum(int(record[p+'_ns']) for p in phases) == int(record['window_ns'])
                assert all(int(record[p+'_ns']) >= 0 for p in phases)
                assert int(record['call_ns']) == int(record['window_ns']) + int(record['outside_ns'])
                assert int(record['reduction_ns']) <= int(record['outside_ns'])
        assert outputs[0] == outputs[1], f'Profiling changed outputs: {dim}, {tokens}, {threads}, {extra}'
        print(f'Pass profiling bit-identical PASS: dim={dim} tokens={tokens} threads={threads} extra={extra}')
