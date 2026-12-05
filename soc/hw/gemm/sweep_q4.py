"""Run from a writable scratch directory with Vitis HLS 2022.2 on PATH."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from check_q4 import loader_metrics, measure

BLOCK64 = False

CSV_FIELDS = ["MHz", "contexts_per_PE", "PEs", "achieved_II", "top_ns", "compute_ns",
              "swiglu_II", "swiglu_ns", "weight_loader_II", "scale_loader_II",
              "weight_loader_ns", "scale_loader_ns",
              "HLS_BRAM18", "HLS_DSP", "HLS_FF", "HLS_LUT", "HLS"]


def variant_tag(mhz, lanes, pes):
    tag = "q4_f%d_b64_o8%s_sg%s" % (mhz, "_l16" if lanes == 16 else "",
                                    "_pe2" if pes == 2 else "")

    return tag + ("_block64_dualhp" if BLOCK64 else "")


def resources(reports):
    tree = ET.parse(reports / "soc_gemm_hw_csynth.xml")
    area = tree.find(".//AreaEstimates/Resources")
    if area is None:
        raise ValueError("missing HLS resource estimates")
    result = []
    for key in ("BRAM_18K", "DSP", "FF", "LUT"):
        value = area.findtext(key)
        if key == "DSP" and value is None:
            value = area.findtext("DSP48E")
        if value is None:
            raise ValueError("missing HLS resource " + key)
        result.append(int(value))
    return result


def recheck(work):
    with (work / "sweep.csv").open() as table:
        previous = list(csv.DictReader(table))
    if not previous:
        raise ValueError("sweep.csv has no variants to recheck")
    output = work / "sweep_rechecked.csv"
    passed = 0
    with output.open("w") as table:
        writer = csv.writer(table)
        writer.writerow(CSV_FIELDS)
        for entry in previous:
            mhz, lanes, pes = (int(entry[key]) for key in ("MHz", "contexts_per_PE", "PEs"))
            if not 100 <= mhz <= 350 or lanes not in (8, 16) or pes not in (1, 2):
                raise ValueError("invalid variant configuration in sweep.csv")
            reports = (work / "soc/hw/hls_work/gemm" / variant_tag(mhz, lanes, pes)
                       / "solution/syn/report")
            ii, top, loop, sg_ii, sg_ns = "", "", "", "", ""
            loaders = ["", "", "", ""]
            area = ["", "", "", ""]
            result = "ERROR"
            try:
                area = resources(reports)
                loaders = list(loader_metrics(reports, mhz))
                ii, top, loop, sg_ii, sg_ns, ok = measure(reports, mhz)
                result = "REPORT_PASS" if ok else "REPORT_REJECT"
                passed += int(ok)
            except (OSError, TypeError, ValueError, ET.ParseError) as exc:
                print(exc, flush=True)
            row = [mhz, lanes, pes, ii, top, loop, sg_ii, sg_ns] + loaders + area + [result]
            writer.writerow(row)
            print(*row, flush=True)
    print("Report-only recheck:", output)
    print("Simulation and synthesis were not rerun; original sweep.csv and logs are preserved.")
    return 0 if passed == len(previous) else 1


def main():
    global BLOCK64, measure, loader_metrics
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recheck", type=Path, metavar="RESULTS_DIR",
                        help="re-evaluate existing HLS reports without running Xilinx tools")
    parser.add_argument("--implement", action="store_true",
                        help="co-simulate, export and route every passing 250/300 MHz variant")
    parser.add_argument("--mhz", nargs="+", type=int, default=[250])
    parser.add_argument("--lanes", nargs="+", type=int, choices=(8, 16), default=[16],
                        help="accumulator contexts per PE")
    parser.add_argument("--pes", nargs="+", type=int, choices=(1, 2), default=[1])
    parser.add_argument("--block64", action="store_true", help="Two adjacent blocks per slot, dual HP weights; requires --lanes 16 --pes 1")
    args = parser.parse_args()
    BLOCK64 = args.block64
    if BLOCK64:
        from check_block64 import measure, loader_metrics
        if args.lanes != [16] or args.pes != [1]:
            parser.error("--block64 requires --lanes 16 --pes 1 (two block dot units)")
    if args.recheck:
        if args.implement:
            parser.error("--recheck cannot be combined with --implement")
        return recheck(args.recheck)
    if any(f < 100 or f > 350 for f in args.mhz):
        parser.error("MHz must be within 100..350")
    if not shutil.which("vitis_hls"):
        parser.error("load Xilinx 2022.2 first")
    if args.implement:
        if not shutil.which("vivado") or any(f not in (250, 300) for f in args.mhz):
            parser.error("implementation requires vivado and only 250/300 MHz targets")
        if bool(os.getenv("SOC_GEMM_BOARD_PART")) == bool(os.getenv("SOC_GEMM_PS_CONFIG")):
            parser.error("set exactly one of SOC_GEMM_BOARD_PART or SOC_GEMM_PS_CONFIG")

    work = Path(tempfile.mkdtemp(prefix="pe-sweep-", dir=str(Path.cwd())))
    print("Results:", work, flush=True)
    src = Path(__file__).resolve().parents[1]
    hw = work / "soc/hw"
    for folder in ("common", "gemm", "vivado/gemm"):
        shutil.copytree(str(src / folder), str(hw / folder),
                        ignore=shutil.ignore_patterns("__pycache__"))
    manifest = {str(p.relative_to(work)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(hw.rglob("*")) if p.is_file()}
    (work / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (work / "arguments.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(src),
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            universal_newlines=True)
    (work / "source_commit.txt").write_text(commit.stdout if commit.returncode == 0
                                           else "Source copied outside Git; see source_manifest.json\n")

    def run(mhz, lanes, pes, stage):
        env = dict(os.environ, SOC_GEMM_WEIGHT_BITS="4", SOC_GEMM_HW_BURST="64",
                   SOC_GEMM_HW_OUTSTANDING="8", SOC_GEMM_HW_PART="xczu3eg-sbva484-1-i",
                   SOC_GEMM_LANES=str(lanes), SOC_GEMM_PES=str(pes),
                   SOC_GEMM_BLOCK64=str(int(BLOCK64)),
                   SOC_GEMM_HW_MHZ=str(mhz), SOC_GEMM_HW_STAGE=stage,
                   SOC_GEMM_BUILD_STAGE="bitstream")
        if stage == "route":
            cmd = ["vivado", "-mode", "batch", "-source", "soc/hw/vivado/gemm/build_vivado.tcl"]
            marker = "GEMM bitstream/HWH/XSA:"
        else:
            cmd = ["vitis_hls", "-f", "soc/hw/gemm/build_hls.tcl"]
            marker = "Q4_0 GEMM HLS stage %s completed:" % stage
        log = work / ("%s_f%d_l%d_pe%d.log" % (stage, mhz, lanes, pes))
        print("Running", log.name, flush=True)
        with log.open("w") as out:
            rc = subprocess.call(cmd, cwd=str(work), env=env, stdout=out, stderr=subprocess.STDOUT)
        content = log.read_text(errors="replace")
        return rc == 0 and marker in content and not re.search(r"^\s*ERROR:", content, re.M)

    candidates = []
    attempted = 0
    with (work / "sweep.csv").open("w") as table:
        writer = csv.writer(table)
        writer.writerow(CSV_FIELDS)
        for mhz in sorted(set(args.mhz), reverse=True):
            for lanes in sorted(set(args.lanes)):
                for pes in sorted(set(args.pes)):
                    attempted += 1
                    tag = variant_tag(mhz, lanes, pes)
                    sol = hw / "hls_work/gemm" / tag / "solution"
                    done = run(mhz, lanes, pes, "synth")
                    ii, top, loop, sg_ii, sg_ns = "", "", "", "", ""
                    area = ["", "", "", ""]
                    loaders = ["", "", "", ""]
                    result = "ERROR"
                    try:
                        area = resources(sol / "syn/report")
                        loaders = list(loader_metrics(sol / "syn/report", mhz))
                        ii, top, loop, sg_ii, sg_ns, ok = measure(sol / "syn/report", mhz)
                        result = "PASS" if ok and done else "REJECT" if not ok else "ERROR"
                    except (OSError, TypeError, ValueError, ET.ParseError) as exc:
                        print(exc, flush=True)
                    row = [mhz, lanes, pes, ii, top, loop, sg_ii, sg_ns] + loaders + area + [result]
                    writer.writerow(row)
                    table.flush()
                    print(*row, flush=True)
                    if result == "PASS":
                        candidates.append((mhz, lanes, pes, tag, sol))

    if not args.implement:
        return 0 if len(candidates) == attempted else 1
    closed = 0
    for mhz, lanes, pes, tag, sol in candidates:
        shutil.copytree(str(sol / "syn/report"), str(work / ("synth_" + tag)))
        if not run(mhz, lanes, pes, "export"):
            continue
        cosim = sol / "sim/report/soc_gemm_hw_cosim.rpt"
        if not cosim.is_file() or not re.search(r"\|\s*Verilog\s*\|\s*Pass\s*\|",
                                                 cosim.read_text(), re.I):
            print("No Verilog PASS in", cosim, flush=True)
            continue
        if not run(mhz, lanes, pes, "route"):
            continue
        stem = hw / "out" / ("gemm_" + tag)
        files = [stem.with_suffix(ext) for ext in (".bit", ".hwh", ".xsa")]
        if all(p.is_file() and p.stat().st_size for p in files):
            closed += 1
            print("CLOSED", mhz, "MHz, GEMM II=1, SwiGLU II=1,", pes, "PE(s),",
                  lanes, "contexts per PE:", stem, flush=True)
            print("Timing report:", hw / "vivado" / ("gemm_" + tag) / "timing_summary.rpt")
            print("Utilization report:", hw / "vivado" / ("gemm_" + tag) / "utilization.rpt")
    print("Closed %d/%d variants; inspect sweep.csv and logs in %s" % (closed, attempted, work))
    return 0 if closed == attempted else 1


if __name__ == "__main__":
    sys.exit(main())
