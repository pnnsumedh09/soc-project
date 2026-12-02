#!/usr/bin/env python3
"""Exercise XRT startup with a sparse simulated physical register map."""
import errno
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
ENV = {k: v for k, v in os.environ.items() if not k.startswith("SOC_GEMV")}


def execute(command, env=ENV):
    result = subprocess.run([str(item) for item in command], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True)
    assert result.returncode == 0, (command, result.returncode, result.stdout, result.stderr)
    assert not result.stderr, result.stderr
    return result.stdout


with tempfile.TemporaryDirectory(prefix="soc-direct-control-") as temporary:
    temporary = Path(temporary)
    cc = os.environ.get("CC", "cc")
    xrt_include = "-I" + str(ROOT / "soc/third_party/xrt/include/xrt")
    includes = ["-I" + str(ROOT / folder) for folder in
                ("soc/sw/gemv", "soc/sw/hal2", "soc/sw/repack")]
    probe = temporary / "xrt-init"
    source = [ROOT / "soc/tests/test_trace_xrt_init.c",
              ROOT / "soc/sw/hal2/soc_gemv_backend_fpga_xrt.c",
              ROOT / "soc/sw/hal2/soc_gemv_hal.c",
              ROOT / "soc/sw/gemv/soc_trace.c"]
    execute([cc, "-std=c11", "-Wall", "-Wextra", "-Werror",
             "-DSOC_GEMM_WEIGHT_BITS=4", "-DSOC_GEMV_WITH_FPGA", "-DSOC_GEMV_XRT_TEST",
             xrt_include] + includes + source + ["-pthread", "-o", probe] +
            ([] if os.uname().sysname == "Darwin" else ["-ldl"]))

    fake_xrt = temporary / ("fake-xrt.dylib" if os.uname().sysname == "Darwin" else "fake-xrt.so")
    execute([cc, "-std=c11", "-DSOC_GEMM_WEIGHT_BITS=4", xrt_include,
             "-dynamiclib" if os.uname().sysname == "Darwin" else "-shared",
             "-fPIC", ROOT / "soc/tests/fake_xrt_for_control_test.c", "-o", fake_xrt])

    memory = temporary / "simulated-physical-memory"
    fd = os.open(str(memory), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        os.ftruncate(fd, 0xa0000000 + 0x10000)
        os.pwrite(fd, (4).to_bytes(4, "little"), 0xa0000000)
    finally:
        os.close(fd)
    env = dict(ENV, SOC_GEMV_TEST_DEVMEM=str(memory),
               SOC_GEMV_LOCK_FILE=str(temporary / "control.lock"),
               SOC_GEMV_XRT_LIBRARY=str(fake_xrt))
    output = execute([probe, 0], env)
    assert "event=CONTROL_MMAP_OK mode=devmem " in output, output
    assert "event=XRT_INIT_OK control=" in output, output
    assert "event=UIO_DISCOVERY_BEGIN" not in output, output
    print("PASS: /dev/mem register mapping initializes without UIO discovery")

    env["SOC_GEMV_TEST_DEVMEM"] = str(temporary / "absent-memory")
    output = execute([probe, errno.ENOENT], env)
    assert "stage=open_devmem" in output, output
    print("PASS: absent /dev/mem reports open_devmem failure")

    env["SOC_GEMV_TEST_DEVMEM"] = str(memory)
    fd = os.open(str(memory), os.O_RDWR)
    try:
        os.pwrite(fd, (0).to_bytes(4, "little"), 0xa0000000)
    finally:
        os.close(fd)
    output = execute([probe, errno.EBUSY], env)
    assert "stage=check_initial_control_register" in output, output
    print("PASS: non-idle control register blocks submission")
