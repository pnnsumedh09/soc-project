#!/usr/bin/env python3
"""Verify compiled defaults equal the validated explicit KQ=1, V=0 configuration."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--bin-dir', type=Path, default=Path(__file__).resolve().parent)
a = p.parse_args()
for name in ('test-neon-kq', 'test-neon-value'):
    subprocess.run([str(a.bin_dir/name)], check=True)
with tempfile.TemporaryDirectory(prefix='attn-defaults-') as directory:
    for threads, tokens in ((1, 1), (2, 1), (1, 2)):
        outputs = []
        for explicit in (False, True):
            env = dict(os.environ, SOC_GEMV='0', SOC_GEMV_TRACE='0', SOC_GEMV_BANDWIDTH='0',
                       SOC_LLM_PROFILE='0', SOC_ATTN_PROFILE='0')
            for key in ('SOC_ATTN_NEON_KQ', 'SOC_ATTN_NEON_VALUE', 'SOC_TEST_VALUE_REFERENCE', 'SOC_TEST_HEAD_DIM'):
                env.pop(key, None)
            if explicit:
                env.update(SOC_ATTN_NEON_KQ='1', SOC_ATTN_NEON_VALUE='0')
            path = Path(directory)/f'{explicit}.bin'
            subprocess.run([str(a.bin_dir/'test-attn-profile'), str(path), str(threads), str(tokens)], env=env, check=True)
            outputs.append(path.read_bytes())
        assert outputs[0] == outputs[1], 'compiled defaults differ from validated settings'
        print(f'PASS defaults == KQ=1/V=0: threads={threads} tokens={tokens}, byte-identical')
