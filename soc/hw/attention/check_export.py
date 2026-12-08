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
    for name,offset in dict(KEYS=0x10,VALUES=0x1c,QUERY=0x28,COLUMNS=0x34,OUTPUT=0x40,NCOLS=0x4c,NROWS=0x54,SCALE=0x5c,STATUS=0x70,SIGNATURE=0x78).items():
        m=re.search(r'\bADDR_'+name+r'_DATA\b\s+(0x[0-9a-fA-F]+)',text)
        # Generated macros carry the IP/control prefix before ADDR_.
        if m is None:m=re.search(r'ADDR_'+name+r'_DATA\s+(0x[0-9a-fA-F]+)',text)
        assert m and int(m[1],16)==offset,(name,m[0] if m else 'missing')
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
