#!/usr/bin/env python3
"""Summarize N=1 jobs. poll_wait is CPU-observed completion, not fabric cycles."""
import argparse
import collections
import csv
from pathlib import Path
import statistics


def summarize(path, drop=2, last=32):
    with Path(path).open() as stream:
        records = list(csv.DictReader(stream))
    if not records:
        raise ValueError('No decode job records')
    bad = [r for r in records if r['complete'] != '1' or r['rc'] != '0']
    if bad:
        raise ValueError(f'{len(bad)} incomplete/failed jobs; inspect CSV before interpreting timings')
    seen = collections.Counter()
    tensors = collections.defaultdict(list)
    groups = collections.defaultdict(list)
    for r in records:
        if r['N'] != '1':
            raise ValueError('Unexpected non-decode record')
        phases = [int(v) for k, v in r.items() if k.endswith('_ns') and k != 'total_ns']
        if min(phases) < 0 or sum(phases) != int(r['total_ns']):
            raise ValueError('Phase accounting failed for sequence ' + r['seq'])
        key = (r['name'], r['M'], r['nb'], r['fused'])
        seen[key] += 1
        if seen[key] <= drop:
            continue
        tensors[key].append(r)
    for calls in tensors.values():
        for r in calls[-last:]:
            groups[(int(r['fused']), int(r['M']), int(r['nb']))].append(r)
    if not groups:
        raise ValueError('No samples remain after warmup removal')
    print(f'Decode only; drop first {drop}, retain last {last} calls per tensor/shape. Times are ms per call.')
    print('Kind        M   nb  Calls     Total     Quant     Cache  CopySync    Submit      Poll     Other')
    def mean(rows, *keys):
        return statistics.mean(sum(int(r[k + '_ns']) for k in keys) for r in rows) / 1e6
    for (fused, m, nb), rows in sorted(groups.items(), reverse=True):
        total = mean(rows, 'total')
        quant = mean(rows, 'quantize')
        cache = mean(rows, 'cache_lookup')
        copy = mean(rows, 'activation_copy', 'activation_sync', 'output_sync', 'output_copy')
        if 'output_prepare_ns' in rows[0]:
            copy += mean(rows, 'output_prepare')
        submit = mean(rows, 'register_submit', 'completion_status', 'ownership_before', 'ownership_after')
        poll = mean(rows, 'poll_wait')
        other = total - quant - cache - copy - submit - poll
        label = 'fused' if fused else 'GEMV'
        print(f'{label:<7} {m:6d} {nb:4d} {len(rows):6d}' + ''.join(
            f'{v:10.4f}' for v in (total, quant, cache, copy, submit, poll, other)))
        if fused:
            print(f'  Fused M={m}, nb={nb}: detailed mean ms/call')
            for key in rows[0]:
                if key.endswith('_ns') and key != 'total_ns':
                    print(f'    {key[:-3]:20s} {mean(rows, key[:-3]):.6f}')
            print(f'  Poll median: {statistics.median(int(r["poll_wait_ns"]) for r in rows)/1e6:.6f} ms')
            print(f'  Uninterrupted dot slots at 250 MHz: {((m+15)//16)*16*nb/250000:.6f} ms')
    print('CopySync includes input/output copies and XRT sync calls.')
    print('Submit includes register/status work and DMA ownership checks.')
    print('Cache includes lookup, lock wait and any repack; Other includes dispatch and buffer setup.')
    print('Poll includes FPGA execution and CPU completion-observation delay; it is not a hardware counter.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--drop', type=int, default=2)
    parser.add_argument('--last', type=int, default=32)
    args = parser.parse_args()
    if args.drop < 0:
        parser.error('--drop must be nonnegative')
    if args.last <= 0:
        parser.error('--last must be positive')
    summarize(args.csv, args.drop, args.last)
