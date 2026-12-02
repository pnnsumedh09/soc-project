#!/usr/bin/env python3
"""Native regression tests using fake sysfs trees; no FPGA/MMIO accesses."""
import errno
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
ENV = {k: v for k, v in os.environ.items() if not k.startswith("SOC_GEMV")}


def execute(command, env=ENV):
    p = subprocess.run([str(x) for x in command], env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, universal_newlines=True)
    assert p.returncode == 0, (command, p.returncode, p.stdout, p.stderr)
    assert not p.stderr, p.stderr
    return p.stdout


with tempfile.TemporaryDirectory(prefix="soc-uio-test-") as tmp:
    tmp = Path(tmp)
    cc = os.environ.get("CC", "cc")
    includes = ["-I" + str(ROOT / p) for p in
                ("soc/sw/gemv", "soc/sw/hal2", "soc/sw/repack")]
    common = [cc, "-std=c11", "-DSOC_GEMM_WEIGHT_BITS=4"] + includes
    trace = ROOT / "soc/sw/gemv/soc_trace.c"
    resolver = ROOT / "soc/sw/hal2/soc_gemv_uio.c"
    probe = tmp / "resolve-uio"
    execute(common + ["-Wall", "-Wextra", "-Werror",
                      ROOT / "soc/tests/test_uio_discovery.c", resolver, trace,
                      "-pthread", "-o", probe])
    xrt_probe = tmp / "xrt-init"
    execute(common + ["-DSOC_GEMV_WITH_FPGA", "-DSOC_GEMV_XRT_TEST",
                      "-I" + str(ROOT / "soc/third_party/xrt/include/xrt"),
                      ROOT / "soc/tests/test_trace_xrt_init.c",
                      ROOT / "soc/sw/hal2/soc_gemv_backend_fpga_xrt.c",
                      ROOT / "soc/sw/hal2/soc_gemv_hal.c", resolver, trace,
                      "-pthread", "-o", xrt_probe] + ([] if os.uname().sysname == "Darwin" else ["-ldl"]))

    sysfs, dev = tmp / "class", tmp / "dev"
    sysfs.mkdir()
    dev.mkdir()
    count = [0]

    def add(index, base="0xa0000000", size="0x10000", offset="0"):
        mapping = sysfs / ("uio" + str(index)) / "maps/map0"
        mapping.mkdir(parents=True, exist_ok=True)
        for key, value in (("addr", base), ("size", size), ("offset", offset)):
            (mapping / key).write_text(value + "\n")
        return mapping

    def check(label, expected=0, device="", mapping="", selected=7, root=None, event=None):
        selected_device = dev / ("uio" + str(selected))
        selected_map = sysfs / ("uio" + str(selected)) / "maps/map0"
        output = execute([probe, root or sysfs, dev, device, mapping, expected,
                          selected_device, selected_map])
        if event:
            assert "event=" + event + " " in output, output
        count[0] += 1
        print("PASS: " + label)
        return output

    check("no UIO class", errno.ENOENT, root=tmp / "absent", event="UIO_DISCOVERY_ERROR")
    check("empty UIO class", errno.ENODEV, event="UIO_NOT_FOUND")
    add(0, base="0xa0010000")
    add(4, base="0xa0020000")
    check("unrelated UIOs including uio4 rejected", errno.ENODEV)
    map7 = add(7, base="0x00000000A0000000")
    check("correct device is uio7, not uio4", event="UIO_SELECTED")
    shutil.rmtree(str(sysfs / "uio4"))
    check("grader reproduction: uio4 absent, uio7 valid")
    add(22)
    check("multiple matches fail explicitly", errno.EEXIST, event="UIO_AMBIGUOUS")
    check("device-only override derives sysfs", device=dev / "uio7")
    check("sysfs-only override derives device", mapping=str(map7) + "/")
    check("paired overrides select amid ambiguity", device=dev / "uio7", mapping=map7)
    check("mismatched overrides rejected", errno.EINVAL, device=dev / "uio22", mapping=map7,
          event="UIO_OVERRIDE_ERROR")
    check("stale explicit uio4 never silently falls back", errno.ENOENT, device=dev / "uio4",
          event="UIO_ATTRIBUTE_ERROR")
    check("wrong address in explicit override rejected", errno.EINVAL, device=dev / "uio0")
    check("non-UIO device-only override rejected", errno.EINVAL, device=dev / "custom")
    check("non-map0 sysfs-only override rejected", errno.EINVAL, mapping=tmp / "custom")
    check("overlong override rejected", errno.ENAMETOOLONG, device="x" * 600)
    shutil.rmtree(str(sysfs / "uio22"))
    # Linux class entries are symlinks; do not depend on dirent.d_type == DT_DIR.
    physical = tmp / "physical-uio7"
    (sysfs / "uio7").rename(physical)
    (sysfs / "uio7").symlink_to(physical, target_is_directory=True)
    check("sysfs symlink accepted")
    (map7 / "size").write_text("0x1000\n")
    check("undersized mapping rejected", errno.ENODEV)
    add(7, offset="0x10")
    check("nonzero offset rejected", errno.ENODEV)
    add(7, base="bad address")
    check("malformed address rejected", errno.ENODEV)
    add(7, base="0x10000000000000000")
    check("overflowing address rejected", errno.ENODEV)
    add(7, base="-0x60000000")
    check("negative address rejected", errno.ENODEV)
    add(7)
    (map7 / "addr").unlink()
    check("missing addr rejected", errno.ENODEV)
    add(7)
    # Broken unrelated entries must not mask the valid accelerator.
    (sysfs / "uio11").symlink_to(tmp / "missing", target_is_directory=True)
    (sysfs / "uio-junk").mkdir()
    check("broken unrelated entries skipped")
    (sysfs / "uio7").unlink()
    (sysfs / "uio12").symlink_to(physical, target_is_directory=True)
    check("enumeration changes to uio12", selected=12)
    map12 = sysfs / "uio12/maps/map0"
    env = dict(ENV, SOC_GEMV_UIO_DEVICE=str(dev / "uio12"), SOC_GEMV_UIO_SYSFS=str(map12),
               SOC_GEMV_LOCK_FILE=str(tmp / "lock"), SOC_GEMV_XRT_LIBRARY=str(tmp / "missing-xrt.so"))
    output = execute([xrt_probe, errno.ENOENT], env)
    assert "event=UIO_SELECTED mode=explicit uio=" + str(dev / "uio12") in output, output
    assert "stage=dlopen_xrt" in output, output
    print("PASS: XRT initialization uses selected device and reaches XRT loading")
    env["SOC_GEMV_UIO_DEVICE"] = str(dev / "uio4")
    output = execute([xrt_probe, errno.EINVAL], env)
    assert "event=UIO_OVERRIDE_ERROR" in output and "stage=resolve_uio" in output, output
    print("PASS: XRT initialization preserves selection failure errno on stdout")

    fake_xrt = tmp / ("fake-xrt.dylib" if os.uname().sysname == "Darwin" else "fake-xrt.so")
    execute([cc, "-std=c11", "-DSOC_GEMM_WEIGHT_BITS=4",
             "-I" + str(ROOT / "soc/third_party/xrt/include/xrt"),
             "-dynamiclib" if os.uname().sysname == "Darwin" else "-shared",
             "-fPIC", ROOT / "soc/tests/fake_xrt_for_control_test.c", "-o", fake_xrt])
    empty_class = tmp / "empty-uio"
    empty_class.mkdir()
    fake_memory = tmp / "fake-devmem"
    fd = os.open(str(fake_memory), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        os.ftruncate(fd, 0xa0000000 + 0x10000)
        os.pwrite(fd, (4).to_bytes(4, "little"), 0xa0000000)
    finally:
        os.close(fd)
    env = dict(ENV, SOC_GEMV_TEST_UIO_CLASS=str(empty_class),
               SOC_GEMV_TEST_DEVMEM=str(fake_memory),
               SOC_GEMV_LOCK_FILE=str(tmp / "direct-control.lock"),
               SOC_GEMV_XRT_LIBRARY=str(fake_xrt))
    output = execute([xrt_probe, 0], env)
    assert "event=CONTROL_FALLBACK " in output, output
    assert "event=CONTROL_MMAP_OK mode=devmem " in output, output
    assert "event=XRT_INIT_OK control=" in output, output
    print("PASS: no UIO binding falls back to physical control mapping")

    env["SOC_GEMV_CONTROL_MODE"] = "devmem"
    env["SOC_GEMV_TEST_UIO_CLASS"] = str(sysfs)
    output = execute([xrt_probe, 0], env)
    assert "event=CONTROL_FORCED mode=devmem " in output, output
    assert "event=CONTROL_MMAP_OK mode=devmem " in output, output
    print("PASS: direct mapping can be forced on a board with UIO")
    env.pop("SOC_GEMV_CONTROL_MODE")
    env["SOC_GEMV_TEST_UIO_CLASS"] = str(empty_class)

    env["SOC_GEMV_TEST_DEVMEM"] = str(tmp / "missing-devmem")
    output = execute([xrt_probe, errno.ENOENT], env)
    assert "stage=open_devmem" in output, output
    print("PASS: missing /dev/mem reports the precise initialization stage")
    print("UIO discovery: {} resolver cases and 5 XRT integration cases passed".format(count[0]))
