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


def measure(reports, mhz):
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
    target = 1000.0 / mhz
    for root in (top, compute):
        if abs(period(root, "TargetClockPeriod") - target) > 0.0051:
            raise ValueError("wrong HLS target")
    top_ns = period(top, "EstimatedClockPeriod")
    loop_ns = period(compute, "EstimatedClockPeriod")
    return ii, top_ns, loop_ns, ii == 1 and max(top_ns, loop_ns) <= target


if __name__ == "__main__":
    ii, top, loop, ok = measure(Path(sys.argv[1]), int(sys.argv[2]))
    print("shared_compute_slots II=%d top_ns=%s loop_ns=%s" % (ii, top, loop))
    if not ok:
        sys.exit("Q4 requires achieved II=1 and both estimates within target")
