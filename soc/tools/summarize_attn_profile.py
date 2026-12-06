#!/usr/bin/env python3
"""Rank sampled CPU attention costs. Estimates include timer cost, not exact cycle counts."""
import argparse
import statistics
from pathlib import Path


def records(path, marker):
    if not path.exists():
        return []
    return [dict(x.split('=', 1) for x in line.split() if '=' in x)
            for line in path.read_text(errors='replace').splitlines() if marker in line]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path, help='directory printed by run_attn_profile.sh')
    p.add_argument('--last', type=int, default=48, help='last attention calls, default 48 (8 tokens for six attention layers)')
    a = p.parse_args()
    if a.last <= 0:
        p.error('--last must be positive')
    for run in sorted(a.directory.glob('stride-*'), key=lambda x: int(x.name.split('-')[1])):
        print('\n' + run.name)
        graphs = [r for r in records(run/'layers.log', 'event=GRAPH ')
                  if r.get('phase') == 'decode' and r.get('completed') == '1'][-8:]
        if graphs:
            for key in ('wall_ms', 'fpga_host_ms', 'cpu_host_ms'):
                print(f'  Last {len(graphs)} decode graphs: median {key}={statistics.median(float(r[key]) for r in graphs):.3f}')
        for line in (run/'cli.log').read_text(errors='replace').splitlines():
            if 'fused SwiGLU' in line:
                print('  ' + line.strip())
        rows = records(run/'attention.log', 'event=ATTENTION ')[-a.last:]
        if not rows:
            print('  No inner-loop samples (expected for stride-0).')
            continue
        print('  K/V types:', ', '.join(sorted({r['k_type'] + '/' + r['v_type'] for r in rows})))
        print('  KV columns:', ', '.join(sorted({r['kv_columns'] for r in rows}, key=int)))
        print(f'  Attention calls={len(rows)}; mean full attention ms/call={statistics.mean(int(r["wall_ns"]) for r in rows)/1e6:.3f}')
        usable = [r for r in rows if int(r['sampled_pairs']) > 0]
        if not usable:
            print('  No sampled pairs; reduce sampling stride.')
            continue
        print(f'  Valid pairs={sum(int(r["valid_pairs"]) for r in rows)}; sampled pairs={sum(int(r["sampled_pairs"]) for r in rows)}')
        print(f'  Clock-pair minimum ns={min(int(r["clock_pair_min_ns"]) for r in rows)} (not subtracted)')
        estimates = {}
        for key in ('kq_ns', 'softmax_ns', 'value_ns'):
            estimates[key] = sum(int(r[key]) * int(r['valid_pairs']) / int(r['sampled_pairs']) for r in usable) / len(usable) / 1e6
        total = sum(estimates.values())
        print('  Phase          estimated ms/call    share of sampled phases')
        for key, estimate in sorted(estimates.items(), key=lambda item: item[1], reverse=True):
            share = 100 * estimate / total if total else 0
            print(f'  {key[:-3]:<14} {estimate:>12.3f} {share:>19.1f}%')
        print('  Estimates exclude mask scanning, Q preparation and final normalization; compare stride 32 vs 128 before choosing a change.')


if __name__ == '__main__':
    main()
