# -*- coding: utf-8 -*-
"""Pre-flight plan: how big is every instance, and how long would the batch take?

The 300 s time limit protects the *solver*, but the model has to be built first,
and that cost is pure Python memory -- it is paid before the solver clock starts.
This script estimates it from the piece count alone (calibrated on measured
models: binaries ~ 7.0 N^2, rows ~ 14.1 N^2).

    python plan_batch.py --instances instances_real
    python plan_batch.py --instances instances_real --jobs 12 --time-limit 300
"""
import argparse
import glob
import json
import os
from collections import defaultdict

BIN_PER_N2 = 7.0
ROW_PER_N2 = 14.1
BYTES_PER_ROW = 220      # python dict + floats in the Spec
BYTES_PER_BIN = 90       # lb/ub/isint lists + name string
SOLVER_FACTOR = 3.0      # Gurobi keeps its own copy of the matrix


def piece_count(o):
    return sum(int(q) * sum(int(d) for d in dj) for q, dj in zip(o["Q"], o["d"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--time-limit", type=float, default=300.0)
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.instances, "*.json")))
    if not files:
        print("no *.json in %r" % a.instances)
        return 2

    buckets = defaultdict(lambda: [0, 0.0, 0.0])   # count, GB per model
    worst = None
    for f in files:
        with open(f, encoding="utf-8") as fh:
            o = json.load(fh)
        N = piece_count(o)
        bins = BIN_PER_N2 * N * N
        rows = ROW_PER_N2 * N * N
        gb = SOLVER_FACTOR * (rows * BYTES_PER_ROW + bins * BYTES_PER_BIN) / 1e9
        b = buckets[N]
        b[0] += 1
        b[1] = max(b[1], gb)
        b[2] += gb
        if worst is None or gb > worst[0]:
            worst = (gb, N, os.path.basename(f))

    print("instances: %d   jobs: %d   time limit: %.0f s"
          % (len(files), a.jobs, a.time_limit))
    print("%5s %6s %10s %12s %10s" % ("N", "count", "bins(eq)", "GB/inst", "wall h"))
    tot_gb_max = 0.0
    tot_inst = 0
    for N in sorted(buckets):
        cnt, gb_max, gb_sum = buckets[N]
        tot_gb_max = max(tot_gb_max, gb_max)
        tot_inst += cnt
        bins = BIN_PER_N2 * N * N
        # every instance may use the full limit; divide by jobs
        wall = cnt * a.time_limit / a.jobs / 3600.0
        print("%5d %6d %10.0f %10.2f %10.2f"
              % (N, cnt, bins, gb_max, wall))

    print("\ntotal instances %d, worst single model %.2f GB, %d x %.2f GB if all"
          " workers peak together = %.1f GB"
          % (tot_inst, worst[0], a.jobs, worst[0], a.jobs * worst[0]))
    print("worst case wall clock (every instance hits the limit): %.1f h"
          % (tot_inst * a.time_limit / a.jobs / 3600.0))
    print("worst instance: N=%d  %s  (%.2f GB)" % (worst[1], worst[2], worst[0]))
    print("Hint: --max-N cuts the tail; the N=1220 instances need tens of GB"
          " for the model alone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
