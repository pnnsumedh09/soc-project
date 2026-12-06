"""Run from a writable scratch directory with Vitis HLS 2022.2 on PATH."""
import argparse
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from check_q4 import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--implement", action="store_true",
                        help="co-simulate, export and route passing 300/250 MHz candidates")
    parser.add_argument("--mhz", nargs="+", type=int, default=[250])
    parser.add_argument("--lanes", nargs="+", type=int, choices=(8, 16), default=[16])
    args = parser.parse_args()
    if any(f < 100 or f > 350 for f in args.mhz):
        parser.error("MHz must be within 100..350")
    if os.getenv("SOC_GEMM_DIAGNOSTIC") == "1" and (args.mhz != [250] or args.lanes != [16]):
        parser.error("F250 diagnostic RTL patch requires --mhz 250 --lanes 16")
    if not shutil.which("vitis_hls"):
        parser.error("load Xilinx 2022.2 first")
    if args.implement:
        if not shutil.which("vivado") or not {250, 300}.intersection(args.mhz):
            parser.error("implementation requires vivado and at least one of 250, 300")
        if bool(os.getenv("SOC_GEMM_BOARD_PART")) == bool(os.getenv("SOC_GEMM_PS_CONFIG")):
            parser.error("set exactly one of SOC_GEMM_BOARD_PART or SOC_GEMM_PS_CONFIG")

    # Snapshot sources into a fresh workspace. Never reuse an old IP or bitstream.
    work = Path(tempfile.mkdtemp(prefix="ii1-", dir=str(Path.cwd())))
    print("Results:", work, flush=True)
    src = Path(__file__).resolve().parents[1]
    hw = work / "soc/hw"
    for folder in ("common", "gemm", "vivado/gemm"):
        shutil.copytree(str(src / folder), str(hw / folder),
                        ignore=shutil.ignore_patterns("__pycache__"))

    def run(mhz, lanes, stage):
        env = dict(os.environ, SOC_GEMM_WEIGHT_BITS="4", SOC_GEMM_HW_BURST="64",
                   SOC_GEMM_HW_OUTSTANDING="8", SOC_GEMM_HW_PART="xczu3eg-sbva484-1-i",
                   SOC_GEMM_LANES=str(lanes), SOC_GEMM_HW_MHZ=str(mhz),
                   SOC_GEMM_HW_STAGE=stage, SOC_GEMM_BUILD_STAGE="bitstream")
        if stage == "route":
            cmd = ["vivado", "-mode", "batch", "-source", "soc/hw/vivado/gemm/build_vivado.tcl"]
            marker = "GEMM bitstream/HWH/XSA:"
        else:
            cmd = ["vitis_hls", "-f", "soc/hw/gemm/build_hls.tcl"]
            marker = "Q4_0 GEMM HLS stage %s completed:" % stage
        log = work / ("%s_f%d_l%d.log" % (stage, mhz, lanes))
        print("Running", log.name, flush=True)
        with log.open("w") as out:
            rc = subprocess.call(cmd, cwd=str(work), env=env, stdout=out, stderr=subprocess.STDOUT)
        content = log.read_text(errors="replace")
        return rc == 0 and marker in content and not re.search(r"^\s*ERROR:", content, re.M)

    candidates = []
    with (work / "sweep.csv").open("w") as table:
        writer = csv.writer(table)
        writer.writerow(["MHz", "lanes", "achieved_II", "top_ns", "compute_ns", "swiglu_II", "swiglu_ns", "HLS"])
        for mhz in sorted(set(args.mhz), reverse=True):
            for lanes in sorted(set(args.lanes)):
                tag = "q4_f%d_b64_o8%s_sg" % (mhz, "_l16" if lanes == 16 else "")
                sol = hw / "hls_work/gemm" / tag / "solution"
                done = run(mhz, lanes, "synth")
                try:
                    ii, top, loop, sg_ii, sg_ns, ok = measure(sol / "syn/report", mhz)
                    result = "PASS" if ok and done else "REJECT" if not ok else "ERROR"
                except (OSError, TypeError, ValueError, ET.ParseError) as exc:
                    print(exc, flush=True)
                    ii, top, loop, sg_ii, sg_ns, result = "", "", "", "", "", "ERROR"
                row = [mhz, lanes, ii, top, loop, sg_ii, sg_ns, result]
                writer.writerow(row)
                table.flush()
                print(*row, flush=True)
                if result == "PASS":
                    candidates.append((mhz, lanes, tag, sol))

    if not args.implement:
        return 0 if candidates else 1
    for mhz, lanes, tag, sol in candidates:
        if mhz not in (250, 300):
            continue
        # Export re-synthesizes and rechecks II and timing, then runs RTL co-sim.
        shutil.copytree(str(sol / "syn/report"), str(work / ("synth_" + tag)))
        if not run(mhz, lanes, "export"):
            continue
        cosim = sol / "sim/report/soc_gemm_hw_cosim.rpt"
        if not cosim.is_file() or not re.search(r"\|\s*Verilog\s*\|\s*Pass\s*\|",
                                                 cosim.read_text(), re.I):
            print("No Verilog PASS in", cosim, flush=True)
            continue
        if os.getenv("SOC_GEMM_DIAGNOSTIC") == "1":
            patcher = hw / "gemm/patch_f250_diag_rtl.py"
            subprocess.run([sys.executable, str(patcher), str(sol / "impl/ip")],
                           check=True)
        if not run(mhz, lanes, "route"):
            continue
        stem = hw / "out" / ("gemm_" + tag)
        files = [stem.with_suffix(ext) for ext in (".bit", ".hwh", ".xsa")]
        if all(p.is_file() and p.stat().st_size for p in files):
            print("CLOSED", mhz, "MHz, GEMM II=1, SwiGLU II=1,", lanes, "lanes:", stem, flush=True)
            print("Timing report:", hw / "vivado" / ("gemm_" + tag) / "timing_summary.rpt")
            return 0
    print("No verified II=1 closure. Inspect sweep.csv and the per-stage logs in", work)
    return 1


if __name__ == "__main__":
    sys.exit(main())
