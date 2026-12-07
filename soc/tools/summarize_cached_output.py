#!/usr/bin/env python3
"""Compare output copy plus both cache synchronization costs in a four-run A/B."""
import collections
import csv
from pathlib import Path
import statistics
import sys

LABELS = ('1-default', '2-cached', '3-cached', '4-default')

def measurements(path):
    grouped = collections.defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            assert r['complete'] == '1' and r['rc'] == '0' and r['N'] == '1', 'Invalid job record'
            phases = [int(v) for k, v in r.items() if k.endswith('_ns') and k != 'total_ns']
            assert min(phases) >= 0 and sum(phases) == int(r['total_ns']), 'Invalid phase accounting'
            grouped[(r['name'], r['M'], r['nb'], r['fused'])].append(r)
    result = collections.defaultdict(list)
    for (_, m, nb, fused), rows in grouped.items():
        rows = rows[2:][-32:]
        assert len(rows) == 32, 'Expected 32 retained calls per tensor; inspect token count'
        result[(int(fused), int(m), int(nb))].extend(rows)
    assert result, 'No samples'
    return result

def main(root):
    data = {label: measurements(root/label/'jobs.csv') for label in LABELS}
    keys = set(data[LABELS[0]])
    assert all(set(d) == keys for d in data.values()), 'Job shapes changed between runs'
    print('Decode ms/call; output path = output_prepare + output_sync + output_copy.')
    print('Kind       M   nb   Mode       Total    Prepare       Sync       Copy    Output path      Poll')
    for key in sorted(keys, reverse=True):
        assert len({len(data[label][key]) for label in LABELS}) == 1, 'Call counts changed'
        for mode, labels in [('default', (LABELS[0], LABELS[3])), ('cached', LABELS[1:3])]:
            rows = [r for label in labels for r in data[label][key]]
            def avg(*phases):
                return statistics.mean(sum(int(r[p+'_ns']) for p in phases) for r in rows)/1e6
            fused, m, nb = key
            values = [avg('total'), avg('output_prepare'), avg('output_sync'), avg('output_copy'),
                      avg('output_prepare', 'output_sync', 'output_copy'), avg('poll_wait')]
            print(f'{"fused" if fused else "GEMV":5s} {m:6d} {nb:4d} {mode:>8s}' + ''.join(f'{v:11.4f}' for v in values))
    print('Profiled timings; poll includes execution and CPU observation. No pure hardware timing claim.')

if __name__ == '__main__':
    main(Path(sys.argv[1]))
