#!/usr/bin/env python3
"""Bound approximate attention error and require exact output on fallback shapes."""
import argparse
import array
import math
import os
from pathlib import Path
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--bin-dir', type=Path, default=Path(__file__).resolve().parent)
a = p.parse_args()
subprocess.run([str(a.bin_dir/'test-vector-exp')], check=True)
# dim, query tokens, threads, register V, register KQ, extra masks/sinks/lengths, inner profiler
cases = ((64,1,1,1,1,0,0), (64,1,1,1,0,0,0), (64,1,1,1,1,1,0), (64,1,1,1,1,2,0),
         (128,1,1,1,1,0,0), (64,2,1,1,1,0,0), (64,1,2,1,1,0,0), (64,1,1,0,1,0,0), (64,1,1,1,1,0,1))
with tempfile.TemporaryDirectory(prefix='vector-exp-check-') as tmp:
    for dim,tokens,threads,rv,rk,extra,profile in cases:
        outputs = []
        for enabled in (0,1):
            dest = Path(tmp)/f'{enabled}.bin'
            env = dict(os.environ, SOC_GEMV='0', SOC_GEMV_TRACE='0', SOC_GEMV_BANDWIDTH='0',
                       SOC_LLM_PROFILE='0', SOC_ATTN_PROFILE=str(profile), SOC_ATTN_PROFILE_PATH=str(Path(tmp)/'inner.log'), SOC_ATTN_NEON_KQ='1',
                       SOC_ATTN_NEON_VALUE='0', SOC_ATTN_REGISTER_VALUE=str(rv), SOC_ATTN_REGISTER_KQ=str(rk),
                       SOC_ATTN_VECTOR_EXP=str(enabled), SOC_TEST_VALUE_REFERENCE='0',
                       SOC_TEST_HEAD_DIM=str(dim), SOC_TEST_ATTN_EXTRA=str(extra))
            result = subprocess.run([str(a.bin_dir/'test-attn-profile'),str(dest),str(threads),str(tokens)],
                                    env=env, capture_output=True, text=True)
            assert result.returncode == 0, result.stdout + result.stderr
            eligible = dim == 64 and tokens == 1 and threads == 1 and rv == 1 and profile == 0
            selected = 'approximate NEON exp with sequential softmax updates selected' in result.stderr
            assert selected == bool(enabled and eligible), result.stderr
            outputs.append(dest.read_bytes())
        if not eligible:
            assert outputs[0] == outputs[1], 'Fallback changed outputs'
        refs, actual = array.array('f'), array.array('f')
        refs.frombytes(outputs[0]); actual.frombytes(outputs[1])
        assert len(refs) == len(actual) and refs
        assert all(math.isfinite(v) for v in actual)
        errors = [abs(x-y)/(1+abs(x)) for x,y in zip(refs,actual)]
        maximum = max(errors)
        # This is a numerical test bound, not a guarantee of benchmark quality.
        assert maximum <= 1e-3, f'Attention error too large: {maximum}'
        changed = sum(x != y for x,y in zip(refs,actual))
        print(f'Attention numerical PASS: dim={dim} tokens={tokens} threads={threads} V={rv} KQ={rk} extra={extra} profile={profile}; changed={changed}/{len(refs)} max_abs_over_1_plus_ref={maximum:.8g}')
print('Numerical checks do not establish unchanged generated tokens or benchmark quality.')
