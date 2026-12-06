#!/usr/bin/env python3
"""Show recent decode polling samples grouped by accelerator job shape."""
import argparse
from collections import defaultdict
import re

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("log")
parser.add_argument("--last", type=int, default=4)
args = parser.parse_args()
if args.last < 1:
    parser.error("--last must be positive")
groups = defaultdict(list)
with open(args.log) as stream:
    for line in stream:
        if "event=POLL_PROFILE " not in line:
            continue
        record = dict(re.findall(r"(\w+)=([^\s]+)", line))
        if record["N"] == "1":
            key = tuple(int(record[k]) for k in ("M", "blocks", "fused", "compute_order"))
            groups[key].append(record)
if not groups:
    raise SystemExit("No decode POLL_PROFILE records found. Use the patched binary with SOC_GEMV_PROFILE=1.")
for (m, blocks, fused, order), records in sorted(groups.items()):
    print("\nM={} blocks={} N=1 fused={} compute_order={} samples={}".format(m, blocks, fused, order, len(records)))
    for r in records[-args.last:]:
        print("job={job} completion={completion} polls={polls} ".format(**r) +
              "wall={:.3f}ms cpu={:.3f}ms gap={:.3f}ms ".format(
                  int(r["wall_ns"]) / 1e6, int(r["thread_cpu_ns"]) / 1e6,
                  int(r["wall_minus_cpu_ns"]) / 1e6) +
              "vol={voluntary_csw} invol={involuntary_csw} errors(wall,cpu,csw)={wall_errno},{cpu_errno},{csw_errno}".format(**r))
