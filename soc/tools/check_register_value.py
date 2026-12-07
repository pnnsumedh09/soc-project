#!/usr/bin/env python3
"""Require bit-identical outputs from kernel and complete attention graphs."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--bin-dir',type=Path,default=Path(__file__).resolve().parent)
a=p.parse_args()
subprocess.run([str(a.bin_dir/'test-register-value')],check=True)
with tempfile.TemporaryDirectory(prefix='register-value-check-') as tmp:
    for dim,tokens,threads in ((64,1,1),(128,1,1),(64,2,1),(64,1,2)):
        outputs=[]
        for enabled in (0,1):
            dest=Path(tmp)/f'{enabled}.bin'
            env=dict(os.environ,SOC_GEMV='0',SOC_GEMV_TRACE='0',SOC_GEMV_BANDWIDTH='0',
                     SOC_LLM_PROFILE='0',SOC_ATTN_PROFILE='0',SOC_ATTN_NEON_KQ='1',
                     SOC_ATTN_NEON_VALUE='0',SOC_ATTN_REGISTER_VALUE=str(enabled),
                     SOC_TEST_VALUE_REFERENCE='0',SOC_TEST_HEAD_DIM=str(dim))
            subprocess.run([str(a.bin_dir/'test-attn-profile'),str(dest),str(threads),str(tokens)],env=env,check=True)
            outputs.append(dest.read_bytes())
        assert outputs[0]==outputs[1], f'Graph output changed: dim={dim} tokens={tokens} threads={threads}'
        print(f'Bit-identical attention PASS: dim={dim} tokens={tokens} threads={threads}; F16/F32, masks, row indices, KV=31/256/513')
