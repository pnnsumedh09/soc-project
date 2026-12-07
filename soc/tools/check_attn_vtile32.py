#!/usr/bin/env python3
"""Compare tiled and original register-V outputs bit for bit on the ARM CPU."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--bin-dir', type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()

with tempfile.TemporaryDirectory(prefix='attn-vtile32-check-') as temp:
    for dim, tokens, threads, extra in (
        (64, 1, 1, 0), (64, 1, 1, 1), (64, 1, 1, 2),
        (128, 1, 1, 0), (64, 2, 1, 0), (64, 1, 2, 0),
    ):
        outputs = []
        for enabled in (0, 1):
            path = Path(temp) / f'{enabled}.bin'
            env = dict(os.environ, SOC_GEMV='0', SOC_ATTN_NEON_KQ='1',
                       SOC_ATTN_NEON_VALUE='0', SOC_ATTN_REGISTER_KQ='1',
                       SOC_ATTN_REGISTER_VALUE='1', SOC_ATTN_VECTOR_EXP='0',
                       SOC_ATTN_STAGE_KV='1', SOC_ATTN_VALUE_TILE32=str(enabled),
                       SOC_ATTN_PASS_PROFILE='0',
                       SOC_TEST_HEAD_DIM=str(dim), SOC_TEST_ATTN_EXTRA=str(extra))
            result = subprocess.run(
                [str(args.bin_dir / 'test-attn-profile'), str(path), str(threads), str(tokens)],
                env=env, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)
            outputs.append(path.read_bytes())
        assert outputs[0] == outputs[1], (dim, tokens, threads, extra)
        print(f'Tiled V bit-identical PASS: dim={dim} tokens={tokens} threads={threads} extra={extra}')
