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


def pipeline_report(reports, loop):
    paths = list(reports.glob("*" + loop + "*_csynth.xml"))
    if len(paths) != 1:
        raise ValueError("missing or ambiguous module for " + loop)
    tree = ET.parse(paths[0])
    nodes = []
    for node in tree.findall(".//SummaryOfLoopLatency/*"):
        name = node.findtext("Name") or node.tag
        # Flattened loop names include their outer loop as a prefix.
        if name == loop or name.endswith("_" + loop):
            nodes.append(node)
    if len(nodes) != 1 or len(nodes[0].findall("PipelineII")) != 1:
        raise ValueError("missing or ambiguous achieved II for " + loop)
    return tree, int(nodes[0].findtext("PipelineII"))


def loader_metrics(reports, mhz):
    quants, quant_ii = pipeline_report(reports, "load_shared_quant_blocks")
    scales, scale_ii = pipeline_report(reports, "load_shared_scale_blocks")
    for tree in (quants, scales):
        if abs(period(tree, "TargetClockPeriod") - 1000.0 / mhz) > 0.0051:
            raise ValueError("wrong loader HLS target")
    return (quant_ii, scale_ii, period(quants, "EstimatedClockPeriod"),
            period(scales, "EstimatedClockPeriod"))


def measure(reports, mhz):
    top = ET.parse(reports / "soc_gemm_hw_csynth.xml")
    compute, ii = pipeline_report(reports, "shared_compute_slots")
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
    target = 1000.0 / mhz
    for root in (top, compute, epilogue):
        if abs(period(root, "TargetClockPeriod") - target) > 0.0051:
            raise ValueError("wrong HLS target")
    top_ns = period(top, "EstimatedClockPeriod")
    loop_ns = period(compute, "EstimatedClockPeriod")
    quant_ii, scale_ii, quant_ns, scale_ns = loader_metrics(reports, mhz)
    ok = (ii == sg_ii == quant_ii == scale_ii == 1 and
          max(top_ns, loop_ns, sg_ns, quant_ns, scale_ns) <= target)
    return ii, top_ns, loop_ns, sg_ii, sg_ns, ok


if __name__ == "__main__":
    ii, top, loop, sg_ii, sg_ns, ok = measure(Path(sys.argv[1]), int(sys.argv[2]))
    print("shared_compute_slots II=%d top_ns=%s loop_ns=%s" % (ii, top, loop))
    print("swiglu_packets II=%d estimate_ns=%s" % (sg_ii, sg_ns))
    quant_ii, scale_ii, quant_ns, scale_ns = loader_metrics(Path(sys.argv[1]), int(sys.argv[2]))
    print("weight_loader II=%d estimate_ns=%s scale_loader II=%d estimate_ns=%s" %
          (quant_ii, quant_ns, scale_ii, scale_ns))
    if not ok:
        sys.exit("Q4 requires compute, SwiGLU and both loaders at II=1 and all estimates within target")
