import tempfile
import unittest
from pathlib import Path
from check_block64 import measure

class Block64Reports(unittest.TestCase):
    def fixture(self, root, loop, index=0, ii=1, ns=3.0):
        (root / ('unit%d_%s_csynth.xml' % (index, loop))).write_text('''<Report>
<TargetClockPeriod>3.333</TargetClockPeriod><EstimatedClockPeriod>%s</EstimatedClockPeriod>
<SummaryOfLoopLatency><outer_%s><PipelineII>%d</PipelineII></outer_%s></SummaryOfLoopLatency>
</Report>''' % (ns, loop, ii, loop))

    def test_accept_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'soc_gemm_hw_csynth.xml').write_text('<Report><TargetClockPeriod>3.333</TargetClockPeriod><EstimatedClockPeriod>3.1</EstimatedClockPeriod></Report>')
            for loop, count in [('block64_weight_beats', 2), ('block64_scale_beats', 2),
                                ('block64_accumulate_slots', 1), ('block64_assemble_beats', 1), ('block64_compute_slots', 1), ('swiglu_packets', 1)]:
                for i in range(count): self.fixture(root, loop, i)
            self.assertTrue(measure(root, 300)[-1])
            self.fixture(root, 'block64_accumulate_slots', ii=2)
            self.assertFalse(measure(root, 300)[-1])
            self.fixture(root, 'block64_accumulate_slots')
            self.fixture(root, 'block64_weight_beats', 1, ii=2)
            self.assertFalse(measure(root, 300)[-1])
            self.fixture(root, 'block64_weight_beats', 1, ns=3.5)
            self.assertFalse(measure(root, 300)[-1])
            (root/'unit1_block64_weight_beats_csynth.xml').unlink()
            with self.assertRaises(ValueError): measure(root, 300)

if __name__ == '__main__': unittest.main()
