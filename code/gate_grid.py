# -*- coding: utf-8 -*-
"""Supplementary experiment 1: dense reserve-gate grid  R in {0,1,...,100, INF}.

Round 3 measured the reserve family at six points (0,1,2,3,5,999) and found a
monotone curve with the optimum at the boundary.  This runner fills the gap
between "sometimes store" and "never store" so the dose-response figure has no
hole, and so the per-instance oracle can be re-computed on a denser grid (a
denser grid can only RAISE the oracle, never lower it -- which is exactly the
honest direction for the "no learnable structure" claim).

Same decoder, same tie-break key, same guard convention as round 3/4:
  base    MWKR + official 0.5B threshold gate          (the reference column)
  gate    MWKR + reserve(R):  store only when len(rt) > R
  guard   min(base, gate)                              (what the method returns)
`R = INF` is gate_never_store (store only when a retrieval is infeasible).

Usage (from the folder that contains `instances_all/`):
    python gate_grid.py --out results_gate_grid.csv --jobs 12
    python gate_grid.py --limit 5            # smoke test
Resumes by (point, seed, gate) if --out exists.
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
    """Find des.py / run_rollout3.py next to this file (or set AHFSP_CODE)."""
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
                          gate_threshold, gate_never_store, make_gate_reserve)

DEFAULT_GRID = "0,1,2,3,4,5,6,8,10,15,20,30,50,100,200,500,999"

FIELDS = ["point", "seed", "design", "N", "n", "k", "m", "K", "kappa", "B", "nf",
          "gate", "R", "cmax_base", "cmax_gate", "cmax", "guard_used",
          "n_gate", "n_gate_store", "store_share",
          "viol", "block", "starve",
          "util_line", "util_robot", "util_fa", "util_station",
          "util_agv", "util_agv_max", "agv_trips",
          "store_peak", "store_mean", "store_p95", "store_p99",
          "slot_peak", "slot_mean", "turnover", "turnover_max", "throughput",
          "wall", "status"]

MET = ("block", "starve", "util_line", "util_robot", "util_fa", "util_station",
       "util_agv", "util_agv_max", "agv_trips", "store_peak", "store_mean",
       "store_p95", "store_p99", "slot_peak", "slot_mean", "turnover",
       "turnover_max", "throughput")


def _mwkr(gate):
    base = [p for p in rule_policies() if p.name == "MWKR"][0]
    return Policy("MWKR", base.seq, base.pick_ret, base.pick_store, gate)


def _run_one(args):
    (path, point, seed, labels, do_verify) = args
    t0 = time.perf_counter()
    rows = []
    try:
        d = json.load(open(path, encoding="utf-8"))
        inst = Inst(d)
        key = {p: random.Random(seed * 100003 + i).random()
               for i, p in enumerate(inst.pieces())}

        base = Decoder(inst, pol=_mwkr(gate_threshold), key=key).run()
        cmax_base = base["Cmax"]

        for label in labels:
            gate_f = (gate_never_store if label == "INF"
                      else make_gate_reserve(int(label)))
            cnt = [0, 0]          # gate calls, calls that chose store

            def counted(dec, st, rt, g=gate_f):
                cnt[0] += 1
                v = g(dec, st, rt)
                if v:
                    cnt[1] += 1
                return v

            t1 = time.perf_counter()
            dec = Decoder(inst, pol=_mwkr(counted), key=key)
            s = dec.run()
            raw = s["Cmax"]
            used = bool(cmax_base <= raw + 1e-9)
            sched = base if used else s
            viol = len(check(inst, sched)) if do_verify else 0

            row = dict(point=point, seed=seed, design=point.split("-")[0],
                       N=d["N"], n=d["n"], k=len(d["d"][0]), m=d["m"],
                       K=d["K"], kappa=d["kappa"], B=d["B"], nf=d["nf"],
                       gate=label, R=("INF" if label == "INF" else int(label)),
                       cmax_base=cmax_base, cmax_gate=raw,
                       cmax=(cmax_base if used else raw), guard_used=int(used),
                       n_gate=cnt[0], n_gate_store=cnt[1],
                       store_share=(cnt[1] / cnt[0] if cnt[0] else ""),
                       viol=viol, wall=time.perf_counter() - t1, status="OK")
            for k2 in MET:
                row[k2] = sched.get(k2, "")
            rows.append(row)
    except Exception as e:                                   # noqa: BLE001
        for label in labels:
            rows.append(dict(point=point, seed=seed, design=point.split("-")[0],
                             gate=label,
                             R=("INF" if label == "INF" else int(label)),
                             wall=time.perf_counter() - t0,
                             status="FAILED_%s: %s" % (type(e).__name__,
                                                       str(e)[:120])))
    return rows


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="dense reserve-gate grid")
    ap.add_argument("--instances", default="instances_all")
    ap.add_argument("--out", default="results_gate_grid.csv")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--grid", default=DEFAULT_GRID,
                    help="comma separated R values (R=0 always store)")
    ap.add_argument("--no-inf", action="store_true",
                    help="skip the INF (never store) row")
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

    Rs = [int(x) for x in a.grid.split(",") if x.strip() != ""]
    gates = [(str(r), make_gate_reserve(r)) for r in Rs]
    if not a.no_inf:
        gates.append(("INF", gate_never_store))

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
        done = set((r["point"], int(r["seed"]), r["gate"]) for r in old
                   if not str(r.get("status", "OK")).startswith("FAILED"))
        new = False
        print("resume: %d rows, %d (instance, gate) done"
              % (len(old), len(done)))

    njson = {t[0]: json.load(open(t[0], encoding="utf-8"))["N"] for t in tasks}
    if a.min_N:
        tasks = [t for t in tasks if njson[t[0]] >= a.min_N]
    if a.max_N:
        tasks = [t for t in tasks if njson[t[0]] <= a.max_N]
    tasks = [t for t in tasks
             if any((t[1], t[2], g[0]) not in done for g in gates)]
    tasks.sort(key=lambda t: ((-1 if a.order == "big" else 1) * njson[t[0]], t[2]))
    if a.limit:
        tasks = tasks[:a.limit]

    todo = [(t[1], t[2], g[0]) for t in tasks for g in gates
            if (t[1], t[2], g[0]) not in done]
    print("gate grid: %d R values (%s), %d instances, %d runs"
          % (len(gates), ",".join(g[0] for g in gates), len(tasks), len(todo)))
    if not tasks:
        print("nothing to do")
        return 0

    payload = []
    for (path, point, seed) in tasks:
        gs = [g[0] for g in gates if (point, seed, g[0]) not in done]
        if gs:
            payload.append((path, point, seed, gs, not a.no_verify))

    f = open(a.out, "w" if a.fresh else "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        w.writeheader()
        f.flush()

    t0 = time.perf_counter()
    nfail = 0
    ndone = 0
    with Pool(a.jobs) as pool:
        for rs in pool.imap_unordered(_run_one, payload, chunksize=1):
            for row in rs:
                w.writerow(row)
                ndone += 1
                if str(row.get("status", "")).startswith("FAILED"):
                    nfail += 1
                    print("!! %s %s %s -> %s" % (row.get("point"),
                                                 row.get("seed"),
                                                 row.get("gate"),
                                                 row.get("status")))
            f.flush()
            if ndone % 300 < 2:
                el = time.perf_counter() - t0
                print("%6d/%d rows  %7.1fs  (%.1f rows/s)  fail %d"
                      % (ndone, len(todo), el, ndone / max(el, 1e-9), nfail))
                sys.stdout.flush()
    f.close()
    print("done: %d rows, %d failed, %.1f min"
          % (ndone, nfail, (time.perf_counter() - t0) / 60.0))
    return 0


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
