#!/usr/bin/env python3
"""Compare FP16 V with FP32 accumulation against identical V values in an F32 cache."""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--bin-dir', type=Path, default=Path(__file__).resolve().parent)
a = p.parse_args()
subprocess.run([str(a.bin_dir/'test-neon-value')], check=True)
with tempfile.TemporaryDirectory(prefix='neon-value-check-') as directory:
    for dim in (64, 96, 128):
        for threads, tokens in ((1, 1), (2, 1), (1, 2)):
            values = []
            for enabled, reference in ((0, 0), (1, 0), (0, 1)):
                output = Path(directory)/f'{enabled}-{reference}.bin'
                env = dict(os.environ, SOC_GEMV='0', SOC_GEMV_TRACE='0', SOC_GEMV_BANDWIDTH='0', SOC_LLM_PROFILE='0', SOC_ATTN_PROFILE='0',
                           SOC_ATTN_NEON_KQ='1', SOC_ATTN_NEON_VALUE=str(enabled),
                           SOC_TEST_VALUE_REFERENCE=str(reference), SOC_TEST_HEAD_DIM=str(dim))
                subprocess.run([str(a.bin_dir/'test-attn-profile'), str(output), str(threads), str(tokens)], env=env, check=True)
                raw = output.read_bytes()
                values.append(struct.unpack(f'{len(raw)//4}f', raw))
            old, new, ref = values
            assert len(old) == len(new) == len(ref)
            assert all(abs(x-y) <= 2e-5*(1+abs(y)) for x,y in zip(new,ref)), 'FP32 reference mismatch'
            print(f'PASS dim={dim} threads={threads} tokens={tokens}: reference_max_abs={max(abs(x-y) for x,y in zip(new,ref)):.9g}; old_rounding_max_abs={max(abs(x-y) for x,y in zip(old,new)):.9g}')
