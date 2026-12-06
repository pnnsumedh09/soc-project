#!/usr/bin/env python3
"""Run A53 kernel and complete attention correctness before model timing."""
import os
from pathlib import Path
import struct
import subprocess
import tempfile

root = Path(__file__).resolve().parent
subprocess.run([str(root/'test-neon-kq')], check=True)
with tempfile.TemporaryDirectory(prefix='neon-kq-check-') as directory:
    for threads, tokens in ((1, 1), (2, 1), (1, 2)):
        values = []
        for enabled in (0, 1):
            output = Path(directory)/f'{enabled}.bin'
            env = dict(os.environ, SOC_GEMV='0', SOC_LLM_PROFILE='0', SOC_ATTN_PROFILE='0',
                       SOC_ATTN_NEON_KQ=str(enabled))
            subprocess.run([str(root/'test-attn-profile'), str(output), str(threads), str(tokens)],
                           env=env, check=True)
            raw = output.read_bytes()
            values.append(struct.unpack(f'{len(raw)//4}f', raw))
        old, new = values
        assert len(old) == len(new)
        assert all(abs(a-b) <= 2e-5*(1+abs(a)) for a,b in zip(old,new)), 'attention mismatch'
        print(f'PASS attention threads={threads} tokens={tokens}: max_abs={max(abs(a-b) for a,b in zip(old,new)):.9g}')
