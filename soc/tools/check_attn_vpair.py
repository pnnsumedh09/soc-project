#!/usr/bin/env python3
"""Compare grouped and sequential V accumulation bit for bit on the ARM CPU."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--bin-dir', type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()

cases = ((64, 1, 1, 0), (64, 1, 1, 2), (64, 1, 1, 1),
         (128, 1, 1, 0), (64, 2, 1, 0), (64, 1, 2, 0))
with tempfile.TemporaryDirectory(prefix='attn-vpair-check-') as temp:
    for dim, tokens, threads, extra in cases:
        outputs = []
        for enabled in (0, 1):
            path = Path(temp) / f'{enabled}.bin'
            env = dict(os.environ, SOC_GEMV='0', SOC_ATTN_NEON_KQ='1',
                       SOC_ATTN_NEON_VALUE='0', SOC_ATTN_REGISTER_KQ='1',
                       SOC_ATTN_REGISTER_VALUE='1', SOC_ATTN_VECTOR_EXP='0',
                       SOC_ATTN_STAGE_KV='1', SOC_ATTN_PAIR_VALUE=str(enabled),
                       SOC_ATTN_PASS_PROFILE='0', SOC_TEST_HEAD_DIM=str(dim),
                       SOC_TEST_ATTN_EXTRA=str(extra), SOC_TEST_Q_HEADS='16',
                       SOC_TEST_KV_HEADS='8')
            result = subprocess.run(
                [str(args.bin_dir / 'test-attn-profile'), str(path), str(threads), str(tokens)],
                env=env, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)
            if (dim, tokens, threads, extra) == (64, 1, 1, 0):
                selected = 'paired V64 selected' in result.stderr
                assert selected == bool(enabled), 'Paired V selection mismatch'
            outputs.append(path.read_bytes())
        assert outputs[0] == outputs[1], (dim, tokens, threads, extra)
        print(f'Paired V attention bit-identical PASS: dim={dim} tokens={tokens} threads={threads} extra={extra}')
