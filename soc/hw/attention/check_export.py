#!/usr/bin/env python3
"""Reject an ABI mismatch or a missed F250/II=1 schedule before implementation."""
import re
import sys
from pathlib import Path
import xml.etree.ElementTree as ET
sol=Path(sys.argv[1])
reports=sol/'syn/report'
if not reports.is_dir():
    raise SystemExit(f'Missing synthesis report directory: {reports} (check BUILD path)')
files=list(reports.glob('*csynth.xml'))
if not files:
    raise SystemExit(f'No csynth.xml reports in {reports} (check BUILD path)')
headers=list((sol/'impl/ip/drivers').rglob('xsoc_attention_hw_hw.h'))
if headers:
    assert len(headers)==1, headers
    text=headers[0].read_text()
    macros={name:int(value,16) for name,value in re.findall(
        r'ADDR_([A-Z0-9_]+)_DATA\s+(0x[0-9a-fA-F]+)',text)}
    # m_axi bundle names appear in the control map for pointer arguments.
    expected={
        ('KEYS_OFFSET','KEYS'):0x10,
        ('VALUES_OFFSET','VALUES'):0x1c,
        ('QUERY',):0x28,
        ('COLUMNS',):0x34,
        ('OUTPUT_R_OFFSET','OUTPUT'):0x40,
        ('NCOLS',):0x4c,
        ('NROWS',):0x54,
        ('SCALE',):0x5c,
        ('STATUS',):0x70,
        ('SIGNATURE',):0x78,
    }
    for names,offset in expected.items():
        actual={name:macros[name] for name in names if name in macros}
        assert actual and all(value==offset for value in actual.values()),(names,hex(offset),actual,macros)
found={}
for p in files:
    root=ET.parse(p).getroot()
    period=root.findtext('.//EstimatedClockPeriod')
    if period: assert float(period)<=4.0,(p.name,period)
    for node in root.iter():
        for label in ('load_kv','kq_slots','softmax_heads','value_slots','write_attention'):
            ii=node.findtext('PipelineII')
            if label in node.tag and ii is not None: found[label]=int(ii)
for label in ('load_kv','kq_slots','softmax_heads','value_slots','write_attention'):
    assert found.get(label)==1,(label,found, [p.name for p in files])
root=ET.parse(sol/'syn/report/soc_attention_hw_csynth.xml').getroot()
print('ATTENTION ABI/timing/II PASS',found)
resources={n.tag:int(n.text) for n in root.findall('.//AreaEstimates/Resources/*') if n.text and n.text.isdigit()}
print('HLS resources:',resources)
assert resources.get('DSP',0)<=280, 'Attention IP leaves insufficient DSP margin for GEMV'
assert resources.get('BRAM_18K',0)<=250, 'Attention IP consumes excessive BRAM'
assert resources.get('LUT',0)<=45000, 'Attention IP consumes excessive LUTs'
if not headers: print('Synth gate passed; ABI check follows IP export')
