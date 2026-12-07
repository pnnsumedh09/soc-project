#!/usr/bin/env python3
"""Host DMA-cache model; board validation is still required."""
import os
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
with tempfile.TemporaryDirectory(prefix='cached-output-') as tmp:
    binary = str(Path(tmp)/'test')
    subprocess.check_call([
        os.environ.get('CC', 'cc'), '-std=c11', '-O1', '-g', '-Wall', '-Wextra', '-Werror',
        '-fsanitize=address,undefined', '-fno-omit-frame-pointer', '-DSOC_GEMM_WEIGHT_BITS=4',
        '-I', 'soc/sw/gemv', '-I', 'soc/sw/repack', '-I', 'soc/sw/hal2',
        '-I', 'soc/third_party/xrt/include/xrt', 'soc/tests/test_cached_output.c',
        'soc/sw/hal2/soc_gemv_hal.c', 'soc/sw/gemv/soc_trace.c', '-lpthread', '-ldl', '-o', binary], cwd=root)
    env = dict(os.environ, SOC_GEMV_TRACE='0', SOC_GEMV_BANDWIDTH='0', SOC_GEMV_PROFILE='0')
    env.pop('SOC_DECODE_PROFILE_PATH', None)
    subprocess.check_call([binary], env=env)
