"""Validate Vitis module reports before co-simulation, IP export or implementation."""
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def period(root, key):
    values = root.findall(".//" + key)
    if len(values) != 1:
        raise ValueError("missing or ambiguous " + key)
    value = float(values[0].text)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("invalid " + key)
    return value


def measure(reports, mhz, gemv_only=False):
    top = ET.parse(reports / "soc_gemm_hw_csynth.xml")
    loop = "shared_compute_slots"
    paths = list(reports.glob("*" + loop + "*_csynth.xml"))
    if len(paths) != 1:
        raise ValueError("missing or ambiguous compute module")
    compute = ET.parse(paths[0])
    nodes = [n for n in compute.findall(".//SummaryOfLoopLatency/*")
             if n.tag == loop or n.findtext("Name") == loop]
    if len(nodes) != 1 or len(nodes[0].findall("PipelineII")) != 1:
        raise ValueError("missing or ambiguous achieved compute II")
    ii = int(nodes[0].findtext("PipelineII"))
    epilogues = []
    for path in reports.glob("*swiglu*_csynth.xml"):
        tree = ET.parse(path)
        for node in tree.findall(".//SummaryOfLoopLatency/*"):
            if "swiglu_packets" in (node.findtext("Name") or node.tag):
                epilogues.append((tree, node))
    if len(epilogues) != 1 or len(epilogues[0][1].findall("PipelineII")) != 1:
        raise ValueError("missing or ambiguous achieved SwiGLU II")
    epilogue, node = epilogues[0]
    sg_ii = int(node.findtext("PipelineII"))
    sg_ns = period(epilogue, "EstimatedClockPeriod")
    # Vitis may flatten the outer tile loop into the reported loop name.
    loaders = ("load_compute_quant_blocks", "load_compute_scale_blocks",
               "load_compute_quant_tail", "load_compute_scale_tail")
    if not gemv_only:
        loaders = ("load_shared_quant_blocks", "load_shared_scale_blocks") + loaders
    for name in loaders:
        paths = list(reports.glob("*" + name + "*_csynth.xml"))
        if len(paths) != 1:
            raise ValueError("missing or ambiguous loader module: " + name)
        tree = ET.parse(paths[0])
        nodes = [n for n in tree.findall(".//SummaryOfLoopLatency/*")
                 if (n.findtext("Name") or n.tag).endswith(name)]
        if len(nodes) != 1 or nodes[0].findtext("PipelineII") != "1":
            raise ValueError("loader must achieve II=1: " + name)
    target = 1000.0 / mhz
    for root in (top, compute, epilogue):
        if abs(period(root, "TargetClockPeriod") - target) > 0.0051:
            raise ValueError("wrong HLS target")
    top_ns = period(top, "EstimatedClockPeriod")
    loop_ns = period(compute, "EstimatedClockPeriod")
    ok = ii == sg_ii == 1 and max(top_ns, loop_ns, sg_ns) <= target
    return ii, top_ns, loop_ns, sg_ii, sg_ns, ok


if __name__ == "__main__":
    gemv_only = len(sys.argv) == 4 and sys.argv[3] == "--gemv-only"
    if len(sys.argv) not in {3, 4} or (len(sys.argv) == 4 and not gemv_only):
        sys.exit("usage: check_q4.py REPORTS MHz [--gemv-only]")
    ii, top, loop, sg_ii, sg_ns, ok = measure(Path(sys.argv[1]), int(sys.argv[2]), gemv_only)
    print("shared_compute_slots II=%d top_ns=%s loop_ns=%s" % (ii, top, loop))
    print("swiglu_packets II=%d estimate_ns=%s" % (sg_ii, sg_ns))
    if not ok:
        sys.exit("Q4 requires both loops at achieved II=1 and all estimates within target")
