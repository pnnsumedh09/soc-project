#!/usr/bin/env python3
"""Check the prefetched-tile control ABI and pipeline reports after HLS export."""
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

solution = Path(sys.argv[1])
reports = solution / 'syn/report'
headers = list((solution / 'impl/ip/drivers').rglob('xsoc_gemm_hw_hw.h'))
if len(headers) != 1:
    raise SystemExit(f'Expected one exported register header, found {headers}')
macros = {name: int(value, 16) for name, value in re.findall(
    r'ADDR_([A-Z0-9_]+)_DATA\s+(0x[0-9a-fA-F]+)', headers[0].read_text())}
expected = {
    ('W_QUANTS_OFFSET', 'W_QUANTS'): 0x10,
    ('W_SCALES_OFFSET', 'W_SCALES'): 0x20,
    ('X_NATIVE_OFFSET', 'X_NATIVE'): 0x30,
    ('Y_OFFSET', 'Y'): 0x40,
    ('M',): 0x50, ('NB',): 0x58, ('N',): 0x60,
    ('STATUS',): 0x68, ('COMMAND',): 0x70,
    ('QUANT_IDENTITY',): 0x78, ('SCALE_IDENTITY',): 0x88,
    ('PREFETCH_RESULT',): 0x98,
}
for keys, offset in expected.items():
    actual = {key: macros[key] for key in keys if key in macros}
    if not actual or any(value != offset for value in actual.values()):
        raise SystemExit(f'{keys} register mismatch: expected {offset:#x}, got {actual}; {macros}')
controls = {name: int(value, 16) for name, value in re.findall(
    r'ADDR_([A-Z0-9_]+)_CTRL\s+(0x[0-9a-fA-F]+)', headers[0].read_text())}
for key, offset in {'STATUS': 0x6c, 'PREFETCH_RESULT': 0x9c}.items():
    if controls.get(key) != offset:
        raise SystemExit(f'{key} valid register mismatch: expected {offset:#x}, got {controls}')
for label in ('prefetch_quant_blocks', 'prefetch_scale_blocks',
              'load_prefetched_quant_blocks', 'load_prefetched_scale_blocks'):
    iis = set()
    for path in reports.glob('*csynth.xml'):
        root = ET.parse(path).getroot()
        for node in root.findall('.//SummaryOfLoopLatency/*'):
            if label in (node.findtext('Name') or node.tag):
                iis.add(node.findtext('PipelineII'))
    if iis != {'1'}:
        raise SystemExit(f'{label} II must be 1, got {iis}')
print('PREFETCH ABI and loader II=1 PASS')
