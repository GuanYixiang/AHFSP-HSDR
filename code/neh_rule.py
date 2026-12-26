# -*- coding: utf-8 -*-
"""Supplementary experiment 3 (appendix): an NEH-style constructive priority.

NEH is the canonical constructive heuristic of the permutation flow shop.  This
problem is *not* a permutation flow shop (family precedence chains, m identical
parallel pre-assembly lines, a single robot, K AGVs, finite buffer), so NEH is
adapted the only defensible way:

  1. build a two-stage surrogate:  m parallel lines  ->  one robot (tL + tU),
     reproducing the decoder's least-loaded line assignment;
  2. order the *orders* with NEH: sort by descending total work, then insert
     one by one at the position that minimises the surrogate makespan;
  3. use the resulting order rank as a static priority key and run the real DES
     once per gate.

The surrogate deliberately ignores the buffer B, the gate, the AGVs and the
final assembly stage -- which is exactly why it is expected to lose here (the
AGV is the bottleneck, utilisation 0.834 vs 0.566 for the robot).  It is
included as an appendix robustness row, not as a main competitor.

Usage (from the folder that contains `instances_all/`):
    python neh_rule.py --out results_neh.csv --jobs 12
    python neh_rule.py --limit 3 --out smoke_neh.csv
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))


def _bootstrap():
    cands = [HERE, os.environ.get("AHFSP_CODE", "")]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "des.py")):
            sys.path.insert(0, c)
            return c
    sys.exit("cannot find des.py: put this file next to it or set AHFSP_CODE")


CODE = _bootstrap()

from des import Decoder                                    # noqa: E402
from verify import check                                    # noqa: E402
from run_rollout3 import (Inst, Policy, rule_policies,      # noqa: E402
                          gate_threshold, gate_never_store)

FIELDS = ["point", "seed", "design", "N", "n", "k", "m", "K", "kappa", "B", "nf",
          "algo", "cmax_mwkr", "cmax_neh_retr", "cmax_neh_thresh",
          "cmax", "gate_used", "viol", "block", "starve",
          "util_line", "util_robot", "util_fa", "util_station",
          "util_agv", "util_agv_max", "agv_trips",
          "store_peak", "store_mean", "store_p95", "store_p99",
          "slot_peak", "slot_mean", "turnover", "turnover_max", "throughput",
          "wall", "status"]

MET = ("block", "starve", "util_line", "util_robot", "util_fa", "util_station",
       "util_agv", "util_agv_max", "agv_trips", "store_peak", "store_mean",
       "store_p95", "store_p99", "slot_peak", "slot_mean", "turnover",
       "turnover_max", "throughput")


# ------------------------------------------------------------------ surrogate
def surrogate_makespan(order, inst):
    """m parallel lines -> one robot, family chains, least-loaded assignment."""
    m = inst.m
    k = inst.k()
    load = [0.0] * m
    robot_free = 0.0
    for i in order:
        fam_done = 0.0
        for j in range(k):
            for _ in range(inst.Q[i] * inst.d[i][j]):
                mm = min(range(m), key=lambda x: load[x])
                st = load[mm] if load[mm] > fam_done else fam_done
                fin = st + inst.tS[i][j][mm]
                load[mm] = fin
                fam_done = fin if fin > fam_done else fam_done
                r0 = robot_free if robot_free > fin else fin
                robot_free = r0 + inst.tL[i][j] + inst.tU[i][j]
    return robot_free


def neh_order(inst):
    """classic NEH on the order level: descending work, then best insertion."""
    k = inst.k()
    work = []
    for i in range(inst.n):
        w = 0.0
        for j in range(k):
            w += inst.Q[i] * inst.d[i][j] * inst.tS[i][j][0]
        work.append(w)
    seq = sorted(range(inst.n), key=lambda i: -work[i])
    order = []
    for i in seq:
        best_pos, best_val = 0, None
        for pos in range(len(order) + 1):
            trial = order[:pos] + [i] + order[pos:]
            v = surrogate_makespan(trial, inst)
            if best_val is None or v < best_val - 1e-12:
                best_pos, best_val = pos, v
        order = order[:best_pos] + [i] + order[best_pos:]
    return order


def _policy(rank, gate):
    return Policy("NEH", lambda dec, p: (rank[p[0]], p[2], p[1], p[3]),
                  lambda dec, c: min(c, key=lambda p: (rank[p[0]], p[2], p[1], p[3])),
                  lambda dec, c: min(c, key=lambda p: (rank[p[0]], p[2], p[1], p[3])),
                  gate)


def _run_one(args):
    (path, point, seed, do_verify) = args
    t0 = time.perf_counter()
    try:
        d = json.load(open(path, encoding="utf-8"))
        inst = Inst(d)
        key = {p: random.Random(seed * 100003 + i).random()
               for i, p in enumerate(inst.pieces())}

        base = [p for p in rule_policies() if p.name == "MWKR"][0]
        mw = Decoder(inst, pol=Policy("MWKR", base.seq, base.pick_ret,
                                      base.pick_store, gate_threshold), key=key).run()
        cmax_mwkr = mw["Cmax"]

        rank = {i: pos for pos, i in enumerate(neh_order(inst))}
        s_r = Decoder(inst, pol=_policy(rank, gate_never_store), key=key).run()
        s_t = Decoder(inst, pol=_policy(rank, gate_threshold), key=key).run()
        use_r = s_r["Cmax"] <= s_t["Cmax"] + 1e-9
        sched = s_r if use_r else s_t
        viol = len(check(inst, sched)) if do_verify else 0

        row = dict(point=point, seed=seed, design=point.split("-")[0],
                   N=d["N"], n=d["n"], k=len(d["d"][0]), m=d["m"], K=d["K"],
                   kappa=d["kappa"], B=d["B"], nf=d["nf"], algo="NEH",
                   cmax_mwkr=cmax_mwkr, cmax_neh_retr=s_r["Cmax"],
                   cmax_neh_thresh=s_t["Cmax"], cmax=sched["Cmax"],
                   gate_used=("retr" if use_r else "thresh"), viol=viol,
                   wall=time.perf_counter() - t0, status="OK")
        for k2 in MET:
            row[k2] = sched.get(k2, "")
        return row
    except Exception as e:                                   # noqa: BLE001
        return dict(point=point, seed=seed, design=point.split("-")[0],
                    algo="NEH", wall=time.perf_counter() - t0,
                    status="FAILED_%s: %s" % (type(e).__name__, str(e)[:120]))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="NEH-style constructive priority")
    ap.add_argument("--instances", default="instances_all")
    ap.add_argument("--out", default="results_neh.csv")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--design", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--min-N", type=int, default=0)
    ap.add_argument("--max-N", type=int, default=0)
    ap.add_argument("--order", choices=["small", "big"], default="big")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    root = a.instances
    man = os.path.join(root, "manifest.csv")
    if not os.path.exists(man):
        print("no manifest.csv in %s" % os.path.abspath(root))
        return 2
    rows = list(csv.DictReader(open(man, encoding="utf-8-sig")))
    seeds = set(int(x) for x in a.seeds.split(",") if x.strip()) if a.seeds else None
    tasks = []
    for r in rows:
        point, seed = r["point"], int(r["seed"])
        if seeds is not None and seed not in seeds:
            continue
        if a.design and not point.startswith(a.design):
            continue
        path = os.path.join(root, r["instance"] + ".json")
        if not os.path.exists(path):
            print("missing instance file: %s" % path)
            return 2
        tasks.append((path, point, seed))

    done = set()
    new = True
    if os.path.exists(a.out) and not a.fresh:
        old = list(csv.DictReader(open(a.out, encoding="utf-8-sig")))
        done = set((r["point"], int(r["seed"])) for r in old
                   if not str(r.get("status", "OK")).startswith("FAILED"))
        new = False
        print("resume: %d rows" % len(old))
    tasks = [t for t in tasks if (t[1], t[2]) not in done]

    njson = {t[0]: json.load(open(t[0], encoding="utf-8"))["N"] for t in tasks}
    if a.min_N:
        tasks = [t for t in tasks if njson[t[0]] >= a.min_N]
    if a.max_N:
        tasks = [t for t in tasks if njson[t[0]] <= a.max_N]
    tasks.sort(key=lambda t: ((-1 if a.order == "big" else 1) * njson[t[0]], t[2]))
    if a.limit:
        tasks = tasks[:a.limit]
    print("NEH: jobs=%d tasks=%d" % (a.jobs, len(tasks)))
    if not tasks:
        print("nothing to do")
        return 0

    payload = [(t[0], t[1], t[2], not a.no_verify) for t in tasks]
    f = open(a.out, "w" if a.fresh else "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        w.writeheader()
        f.flush()
    t0 = time.perf_counter()
    nfail = 0
    with Pool(a.jobs) as pool:
        for i, row in enumerate(pool.imap_unordered(_run_one, payload,
                                                    chunksize=1), 1):
            w.writerow(row)
            f.flush()
            if str(row["status"]).startswith("FAILED"):
                nfail += 1
                print("!! %s %s -> %s" % (row["point"], row["seed"],
                                          row["status"]))
            if i % 20 == 0 or i == len(tasks):
                print("%5d/%d %6.1fs fail %d N=%s neh=%s mwkr=%s"
                      % (i, len(tasks), time.perf_counter() - t0, nfail,
                         row.get("N", "?"), row.get("cmax", "?"),
                         row.get("cmax_mwkr", "?")))
                sys.stdout.flush()
    f.close()
    print("done: %d rows, %d failed, %.1f min"
          % (len(tasks), nfail, (time.perf_counter() - t0) / 60.0))
    return 0


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
