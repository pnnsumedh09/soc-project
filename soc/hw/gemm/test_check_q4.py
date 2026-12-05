"""Regression tests using synthetic reports with the observed Vitis loop naming."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from check_q4 import loader_metrics, measure, pipeline_report
from sweep_q4 import CSV_FIELDS, variant_tag


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name)
        self.reports = (self.work / "soc/hw/hls_work/gemm" / variant_tag(350, 16, 2)
                        / "solution/syn/report")
        self.reports.mkdir(parents=True)
        self.write_report("soc_gemm_hw", estimate=2.6)
        self.write_report("shared_compute_slots", loop="shared_compute_slots", estimate=2.6)
        self.write_report("swiglu_packets", loop="swiglu_packets", estimate=2.519)
        for kind in ("quant", "scale"):
            loop = "load_shared_%s_blocks" % kind
            self.write_report(loop, loop="load_shared_%s_tiles_" % kind + loop)

    def tearDown(self):
        self.tmp.cleanup()

    def write_report(self, name, loop=None, estimate=2.286, ii=1):
        root = ET.Element("Report")
        ET.SubElement(root, "TargetClockPeriod").text = str(1000.0 / 350)
        perf = ET.SubElement(root, "PerformanceEstimates")
        # The reported module is not itself pipelined; its flattened loop is.
        ET.SubElement(perf, "PipelineType").text = "no"
        timing = ET.SubElement(perf, "SummaryOfTimingAnalysis")
        ET.SubElement(timing, "EstimatedClockPeriod").text = str(estimate)
        overall = ET.SubElement(perf, "SummaryOfOverallLatency")
        ET.SubElement(overall, "Interval-min").text = "3"
        ET.SubElement(overall, "Interval-max").text = "5912133642"
        if loop:
            node = ET.SubElement(ET.SubElement(perf, "SummaryOfLoopLatency"), loop)
            ET.SubElement(node, "PipelineII").text = str(ii)
            ET.SubElement(node, "PipelineDepth").text = "10"
        area = ET.SubElement(ET.SubElement(root, "AreaEstimates"), "Resources")
        for resource in ("BRAM_18K", "DSP", "FF", "LUT"):
            ET.SubElement(area, resource).text = "0"
        path = self.reports / (name + "_csynth.xml")
        ET.ElementTree(root).write(path)
        return path

    def test_flattened_loaders(self):
        self.assertEqual(loader_metrics(self.reports, 350), (1, 1, 2.286, 2.286))
        self.assertTrue(measure(self.reports, 350)[-1])

    def test_exact_loop_name(self):
        self.write_report("load_shared_quant_blocks", loop="load_shared_quant_blocks")
        self.assertEqual(pipeline_report(self.reports, "load_shared_quant_blocks")[1], 1)

    def test_name_element(self):
        path = self.reports / "load_shared_quant_blocks_csynth.xml"
        tree = ET.parse(path)
        node = tree.find(".//SummaryOfLoopLatency/*")
        ET.SubElement(node, "Name").text = node.tag
        node.tag = "Loop"
        tree.write(path)
        self.assertEqual(pipeline_report(self.reports, "load_shared_quant_blocks")[1], 1)

    def test_ambiguous_match_rejected(self):
        path = self.reports / "load_shared_quant_blocks_csynth.xml"
        tree = ET.parse(path)
        node = ET.SubElement(tree.find(".//SummaryOfLoopLatency"), "load_shared_quant_blocks")
        ET.SubElement(node, "PipelineII").text = "1"
        tree.write(path)
        with self.assertRaisesRegex(ValueError, "ambiguous achieved II"):
            pipeline_report(self.reports, "load_shared_quant_blocks")

    def test_unrelated_names_rejected(self):
        for name in ("notload_shared_quant_blocks", "load_shared_quant_blocks_other"):
            with self.subTest(name=name):
                self.write_report("load_shared_quant_blocks", loop=name)
                with self.assertRaisesRegex(ValueError, "missing or ambiguous achieved II"):
                    pipeline_report(self.reports, "load_shared_quant_blocks")

    def test_loader_ii_two_rejected(self):
        self.write_report("load_shared_quant_blocks",
                          loop="load_shared_quant_tiles_load_shared_quant_blocks", ii=2)
        self.assertFalse(measure(self.reports, 350)[-1])

    def test_recheck_preserves_original_files_and_needs_no_tools(self):
        original = self.work / "sweep.csv"
        with original.open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerow({"MHz": 350, "contexts_per_PE": 16, "PEs": 2, "HLS": "ERROR"})
        before = {path: path.read_bytes() for path in self.work.rglob("*") if path.is_file()}
        script = Path(__file__).with_name("sweep_q4.py")
        result = subprocess.run([sys.executable, str(script), "--recheck", str(self.work)],
                                env=dict(os.environ, PATH=""), stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        for path, data in before.items():
            self.assertEqual(path.read_bytes(), data)
        with (self.work / "sweep_rechecked.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["HLS"], "REPORT_PASS")
        self.assertEqual(rows[0]["weight_loader_II"], "1")
        self.assertEqual(rows[0]["weight_loader_ns"], "2.286")


if __name__ == "__main__":
    unittest.main()
