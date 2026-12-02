#!/usr/bin/env python3
"""Aggregate opt-in [soc-profile] STAGE lines from a llama-cli/server log."""

import argparse
import collections
import re


def fields(line):
    if "[soc-profile] event=STAGE " not in line:
        return None
    return dict(re.findall(r"([a-z_]+)=([^ ]+)", line))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", help="SOC_LLM_PROFILE_PATH or combined CLI log")
    ap.add_argument("--phase", choices=("prefill", "decode"), help="restrict to a phase")
    args = ap.parse_args()

    totals = collections.defaultdict(lambda: [0, 0.0, 0.0, 0])
    with open(args.log, encoding="utf-8", errors="replace") as stream:
        for line in stream:
            item = fields(line)
            if not item or (args.phase and item["phase"] != args.phase):
                continue
            key = (item["phase"], int(item["layer"]), item["stage"])
            row = totals[key]
            row[0] += 1
            row[1] += float(item["wall_ms"])
            row[2] += float(item["fpga_host_ms"])
            row[3] += int(item["fpga_ops"])

    print("phase    layer  stage                          calls   total_ms   avg_ms  fpga_host_ms  fpga_ops")
    for (phase, layer, stage), (calls, total, fpga, fpga_ops) in sorted(totals.items()):
        print("{:<8} {:>5}  {:<30} {:>5} {:>10.3f} {:>8.3f} {:>13.3f} {:>9}".format(
            phase, layer, stage, calls, total, total / calls, fpga, fpga_ops))

    layers = collections.defaultdict(lambda: [0.0, 0.0, 0])
    for (phase, layer, _), (_, total, fpga, fpga_ops) in totals.items():
        row = layers[(phase, layer)]
        row[0] += total
        row[1] += fpga
        row[2] += fpga_ops
    print("\nphase    layer   total_ms  fpga_host_ms  fpga_ops")
    for (phase, layer), (total, fpga, fpga_ops) in sorted(layers.items()):
        print("{:<8} {:>5} {:>10.3f} {:>13.3f} {:>9}".format(
            phase, layer, total, fpga, fpga_ops))


if __name__ == "__main__":
    main()
