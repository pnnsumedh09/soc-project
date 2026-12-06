#!/usr/bin/env python3
import sys
from pathlib import Path
from statistics import median, mean

def records(path, marker):
    if not path.exists(): return []
    return [dict(p.split('=', 1) for p in line.split() if '=' in p)
            for line in path.read_text(errors='replace').splitlines() if marker in line]

print('KQ enabled in all runs. V off: 1/4; FP32 V accumulator on: 2/3.')
print('Run             Graph ms     CPU ms    FPGA ms    Attention ms/call')
for directory in sorted(Path(sys.argv[1]).glob('[1-4]-neon-*')):
    graphs = [r for r in records(directory/'layers.log', 'event=GRAPH ')
              if r.get('phase') == 'decode' and r.get('completed') == '1'][-8:]
    attention = records(directory/'attention.log', 'event=ATTENTION ')[-48:]
    if graphs and attention:
        print(f'{directory.name:<15} {median(float(r["wall_ms"]) for r in graphs):10.3f}'
              f' {median(float(r["cpu_host_ms"]) for r in graphs):10.3f}'
              f' {median(float(r["fpga_host_ms"]) for r in graphs):10.3f}'
              f' {mean(int(r["wall_ns"]) for r in attention)/1e6:20.3f}')
        print(f'  Samples: {len(graphs)} graphs, {len(attention)} attention calls')
    for line in (directory/'cli.log').read_text(errors='replace').splitlines():
        if any(x in line for x in ('eval time', 'total time', 'tokens per second', 'Generation:', 'PROCESS_ELAPSED_SECONDS=')):
            print(directory.name, line.strip())
