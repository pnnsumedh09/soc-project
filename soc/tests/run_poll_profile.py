#!/usr/bin/env python3
"""Host checks: polling measurements must not alter HAL transactions."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
env = dict(os.environ, SOC_GEMV_TRACE="0", SOC_GEMV_BANDWIDTH="0")

with tempfile.TemporaryDirectory(prefix="soc-poll-profile-") as tmp:
    common = [os.environ.get("CC", "cc"), "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
              "-DSOC_GEMM_WEIGHT_BITS=4", "-I", "soc/sw/gemv", "-I", "soc/sw/hal2",
              "-I", "soc/sw/repack", "-I", "soc/hw/common"]
    binaries = {}
    for name, sources in (
        ("sleep", ["soc/tests/test_poll_profile.c"]),
        ("hal", ["soc/tests/test_trace_hal.c", "soc/sw/hal2/soc_gemv_hal.c"]),
    ):
        binary = str(Path(tmp) / name)
        subprocess.check_call(common + sources + ["soc/sw/gemv/soc_trace.c", "-lpthread", "-o", binary], cwd=str(ROOT))
        binaries[name] = binary

    def run(name, enabled):
        output = subprocess.check_output([binaries[name]], env=dict(env, SOC_GEMV_PROFILE=str(enabled)), universal_newlines=True)
        records = [dict(re.findall(r"(\w+)=([^\s]+)", line)) for line in output.splitlines() if "event=POLL_PROFILE " in line]
        return records

    assert not run("sleep", 0)
    assert not run("hal", 0)
    sleep, = run("sleep", 1)
    assert sleep["wall_errno"] == sleep["cpu_errno"] == "0"
    assert int(sleep["wall_ns"]) >= 15000000
    assert int(sleep["wall_minus_cpu_ns"]) >= 10000000
    assert sleep["N"] == "1" and sleep["fused"] == sleep["compute_order"] == "1"
    if sys.platform.startswith("linux"):
        assert sleep["csw_errno"] == "0" and int(sleep["voluntary_csw"]) >= 1
    else:
        assert sleep["csw_errno"] != "0"  # No process-wide substitute for thread counters.
    records = run("hal", 1)
    assert len(records) == 9
    assert sum(r["completion"] == "timeout" for r in records) == 1
    assert [int(r["job"]) for r in records] == list(range(1, 10))
    assert any(r["compute_order"] == "1" and r["fused"] == "1" and r["N"] == "1" for r in records)
    assert all(r["wall_errno"] == r["cpu_errno"] == "0" for r in records)
print("poll profile PASS: disabled silence, elapsed vs thread CPU, errno preservation, flags, timeout, unchanged HAL register counts")
