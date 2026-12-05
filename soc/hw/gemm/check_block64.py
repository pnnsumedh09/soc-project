"""Fail closed on missing block64 pipelines, II violations or timing estimates."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from check_q4 import period


def pipelines(reports, loop, expected, mhz):
    found = []
    for path in sorted(reports.glob('*' + loop + '*_csynth.xml')):
        tree = ET.parse(path)
        nodes = [node for node in tree.findall('.//SummaryOfLoopLatency/*')
                 if (node.findtext('Name') or node.tag) == loop or
                 (node.findtext('Name') or node.tag).endswith('_' + loop)]
        if len(nodes) != 1 or len(nodes[0].findall('PipelineII')) != 1:
            raise ValueError('missing or ambiguous II: ' + str(path))
        if abs(period(tree, 'TargetClockPeriod') - 1000.0 / mhz) > 0.0051:
            raise ValueError('wrong target: ' + str(path))
        found.append((int(nodes[0].findtext('PipelineII')), period(tree, 'EstimatedClockPeriod')))
    if len(found) != expected:
        raise ValueError('%s: expected %d pipeline reports, found %d' % (loop, expected, len(found)))
    return max(x[0] for x in found), max(x[1] for x in found)


def loader_metrics(reports, mhz):
    qi, qt = pipelines(reports, 'block64_weight_beats', 2, mhz)
    si, st = pipelines(reports, 'block64_scale_beats', 2, mhz)
    return qi, si, qt, st


def measure(reports, mhz):
    top = ET.parse(reports / 'soc_gemm_hw_csynth.xml')
    target = 1000.0 / mhz
    if abs(period(top, 'TargetClockPeriod') - target) > 0.0051:
        raise ValueError('wrong top target')
    top_ns = period(top, 'EstimatedClockPeriod')
    ci, ct = pipelines(reports, 'block64_compute_slots', 1, mhz)
    ri, rt = pipelines(reports, 'block64_accumulate_slots', 1, mhz)
    ai, at = pipelines(reports, 'block64_assemble_beats', 1, mhz)
    gi, gt = pipelines(reports, 'swiglu_packets', 1, mhz)
    qi, si, qt, st = loader_metrics(reports, mhz)
    ok = ci == ri == ai == gi == qi == si == 1 and max(top_ns, ct, rt, at, gt, qt, st) <= target
    return max(ci, ri), top_ns, max(ct, rt), gi, gt, ok


if __name__ == '__main__':
    reports, mhz = Path(sys.argv[1]), int(sys.argv[2])
    result = measure(reports, mhz)
    print('block64 compute_II=%s top_ns=%s compute_ns=%s swiglu_II=%s swiglu_ns=%s' % result[:5])
    print('weight_II=%s scale_II=%s weight_ns=%s scale_ns=%s' % loader_metrics(reports, mhz))
    print('accumulator II/ns:', pipelines(reports, 'block64_accumulate_slots', 1, mhz))
    print('assembler II/ns:', pipelines(reports, 'block64_assemble_beats', 1, mhz))
    if not result[-1]:
        sys.exit('Block64 requires all pipelines II=1 and all periods within target')
