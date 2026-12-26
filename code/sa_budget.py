# -*- coding: utf-8 -*-
"""M2: simulated annealing with the *matched* evaluation budget.

The comparator used in the paper so far ran SA with 121 objective evaluations
(120 iterations + the MWKR start).  OSRA spends 1 + 2d evaluations per instance
(d = number of gate decision points on its trajectory), 446 on average and up
to ~2,500 on the N = 1220 block.  This runner therefore gives SA exactly the
same number of DES evaluations as OSRA spent on that same instance, read from
`osra_evals.csv`.

Design kept identical to the original SA (section 6.6 of the v2 document):
  * start       : the MWKR priority order
  * move        : swap two positions of the piece permutation
  * decode      : rank policy on the same dispatcher as every other algorithm
                  (highest-ranked piece is retrieved / stored first)
  * gate        : the official threshold rule  (--gate thresh, default)
                  or retrieve-first             (--gate retr, optional M2b)
  * cooling     : linear, T0 = 3% of the initial Cmax, down to 0
Only the budget changes, so the comparison isolates "same algorithm, fair budget".

Anytime columns best_50/best_100/best_200/best_400/best_800/best_1600 record the
best Cmax seen at that many evaluations, so the quality-budget curve is free.

Rows are written and flushed one by one; re-running the same --out resumes.
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from des import Decoder                                    # noqa: E402
from verify import check                                    # noqa: E402
from run_rollout3 import (Inst, Policy, rule_policies,             # noqa: E402
                          gate_threshold, gate_never_store)

CKPTS = (50, 100, 200, 400, 800, 1600)
FIELDS = ["point", "seed", "design", "N", "n", "k", "m", "K", "kappa", "B", "nf",
          "algo", "gate", "budget", "evals", "n_accept",
          "cmax_mwkr", "cmax_start", "start_eq_mwkr", "cmax_sa",
          "best_50", "best_100", "best_200",
          "best_400", "best_800", "best_1600",
          "viol", "block", "starve",
          "util_line", "util_robot", "util_fa", "util_station",
          "util_agv", "util_agv_max", "agv_trips",
          "store_peak", "store_mean", "store_p95", "store_p99",
          "slot_peak", "slot_mean", "turnover", "turnover_max", "throughput",
          "wall", "status"]


# ---------------------------------------------------------------- policies
def _mwkr_policy(gate):
    """The MWKR rule exactly as the six-rule panel builds it, with `gate`."""
    base = [p for p in rule_policies() if p.name == "MWKR"][0]
    return Policy("MWKR", base.seq, base.pick_ret, base.pick_store, gate)


def _rank_policy(rank, gate):
    """rank[p] = position in the permutation; smaller = higher priority.

    Storage takes the highest-priority piece (max of -rank), exactly as the
    original SA did -- both axes are "serve the most important piece first".
    """
    return Policy("SA", lambda d, p: rank[p],
                  lambda d, c: min(c, key=lambda p: rank[p]),
                  lambda d, c: max(c, key=lambda p: -rank[p]),
                  gate)


# ------------------------------------------------------------------ worker
def _run_one(args):
    (path, point, seed, gate_name, budget, do_verify) = args
    t0 = time.perf_counter()
    gate = gate_threshold if gate_name == "thresh" else gate_never_store
    try:
        d = json.load(open(path, encoding="utf-8"))
        inst = Inst(d)
        pieces = inst.pieces()

        # 1. MWKR with the official gate (reference column, not counted)
        dec = Decoder(inst, pol=_mwkr_policy(gate_threshold))
        s_mwkr = dec.run()
        cmax_mwkr = s_mwkr["Cmax"]
        tau = dec._tau()

        # 2. the start solution of the SA (MWKR order under *this* gate)
        seq = sorted(pieces, key=lambda p: (-tau[p[2]], p))
        rank0 = {p: i for i, p in enumerate(seq)}
        start = Decoder(inst, pol=_rank_policy(rank0, gate)).run()["Cmax"]

        # 3. annealing
        rng = random.Random(seed * 7919 + 13)
        cur, best = start, start
        best_seq = list(seq)
        T0 = 0.03 * max(start, 1.0)
        n_eval, n_acc = 1, 0
        best_at = {}
        ck = [c for c in CKPTS if c <= budget]
        ci = 0
        for it in range(budget):
            T = T0 * (1.0 - it / max(1, budget)) + 1e-9
            i = rng.randrange(len(seq))
            j = rng.randrange(len(seq))
            seq[i], seq[j] = seq[j], seq[i]
            rank = {p: k for k, p in enumerate(seq)}
            val = Decoder(inst, pol=_rank_policy(rank, gate)).run()["Cmax"]
            n_eval += 1
            ok = val <= cur or rng.random() < math.exp(-(val - cur) / T)
            if ok:
                cur = val
                n_acc += 1
                if val < best - 1e-12:
                    best = val
                    best_seq = list(seq)
            else:
                seq[i], seq[j] = seq[j], seq[i]
            while ci < len(ck) and n_eval >= ck[ci]:
                best_at["best_%d" % ck[ci]] = best
                ci += 1

        # 4. re-run the incumbent once to get its schedule (for the verifier)
        rank = {p: k for k, p in enumerate(best_seq)}
        final = Decoder(inst, pol=_rank_policy(rank, gate)).run()
        viol = len(check(inst, final)) if do_verify else 0

        row = dict(point=point, seed=seed, design=point.split("-")[0],
                   N=d["N"], n=d["n"], k=len(d["d"][0]), m=d["m"], K=d["K"],
                   kappa=d["kappa"], B=d["B"], nf=d["nf"],
                   algo="SA", gate=gate_name, budget=budget, evals=n_eval,
                   n_accept=n_acc, cmax_mwkr=cmax_mwkr, cmax_start=start,
                   start_eq_mwkr=int(abs(start - cmax_mwkr) <= 1e-9),
                   cmax_sa=final["Cmax"], viol=viol,
                   wall=time.perf_counter() - t0, status="OK")
        for c in CKPTS:
            row["best_%d" % c] = best_at.get("best_%d" % c, "")
        for k2 in ("block", "starve", "util_line", "util_robot", "util_fa",
                   "util_station", "util_agv", "util_agv_max", "agv_trips",
                   "store_peak", "store_mean", "store_p95", "store_p99",
                   "slot_peak", "slot_mean", "turnover", "turnover_max",
                   "throughput"):
            row[k2] = final.get(k2, "")
        return row
    except Exception as e:                                   # noqa: BLE001
        return dict(point=point, seed=seed, design=point.split("-")[0],
                    algo="SA", gate=gate_name, budget=budget,
                    wall=time.perf_counter() - t0,
                    status="FAILED_%s: %s" % (type(e).__name__, str(e)[:120]))


# -------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="SA with a matched DES budget")
    ap.add_argument("--instances", default="instances_all")
    ap.add_argument("--out", default="results_sa_budget.csv")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--gate", choices=["thresh", "retr"], default="thresh")
    ap.add_argument("--budget-table", default="osra_evals.csv",
                    help="csv with point,seed,evals (OSRA's spend per instance)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiply the matched budget (0.5 = half of OSRA)")
    ap.add_argument("--default-budget", type=int, default=450,
                    help="budget when the instance is missing from the table")
    ap.add_argument("--max-budget", type=int, default=0,
                    help="hard cap on the budget (0 = no cap)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--design", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--min-N", type=int, default=0)
    ap.add_argument("--max-N", type=int, default=0)
    ap.add_argument("--order", choices=["small", "big"], default="big")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    return ap.parse_args(argv)


def load_budget(path, scale, default, cap):
    out = {}
    if path and os.path.exists(path):
        for r in csv.DictReader(open(path, encoding="utf-8-sig")):
            try:
                b = int(round(float(r["evals"]) * scale))
            except (KeyError, ValueError):
                continue
            out[(r["point"], int(r["seed"]))] = max(1, b)
    if cap:
        out = {k: min(v, cap) for k, v in out.items()}
    return out, max(1, int(round(default * scale)))


def main(argv=None):
    a = parse_args(argv)
    root = a.instances
    man_path = os.path.join(root, "manifest.csv")
    if not os.path.exists(man_path):
        print("no manifest.csv in %s" % os.path.abspath(root))
        return 2
    rows = list(csv.DictReader(open(man_path, encoding="utf-8-sig")))
    budget, dflt = load_budget(a.budget_table, a.scale, a.default_budget,
                               a.max_budget)
    if not budget:
        print("!! no budget table (%s); every instance gets %d evals"
              % (a.budget_table, dflt))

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
        tasks.append((path, point, seed, budget.get((point, seed), dflt)))

    done = set()
    new = True
    if os.path.exists(a.out) and not a.fresh:
        old = list(csv.DictReader(open(a.out, encoding="utf-8-sig")))
        done = set((r["point"], int(r["seed"])) for r in old
                   if not str(r.get("status", "OK")).startswith("FAILED"))
        new = False
        print("resume: %d rows in %s" % (len(old), a.out))
    tasks = [t for t in tasks if (t[1], t[2]) not in done]

    njson = {t[0]: json.load(open(t[0], encoding="utf-8"))["N"] for t in tasks}
    if a.min_N:
        tasks = [t for t in tasks if njson[t[0]] >= a.min_N]
    if a.max_N:
        tasks = [t for t in tasks if njson[t[0]] <= a.max_N]
    tasks.sort(key=lambda t: ((-1 if a.order == "big" else 1) * njson[t[0]], t[2]))
    if a.limit:
        tasks = tasks[:a.limit]
    total = len(tasks)
    tot_evals = sum(t[3] for t in tasks)
    print("SA gate=%s jobs=%d tasks=%d matched evals=%d (scale=%.2f)"
          % (a.gate, a.jobs, total, tot_evals, a.scale))
    if total == 0:
        print("nothing to do")
        return 0

    payload = [(t[0], t[1], t[2], a.gate, t[3], not a.no_verify) for t in tasks]
    remain = {n: 0 for n in set(njson[t[0]] for t in tasks)}
    for t in tasks:
        remain[njson[t[0]]] += 1
    t_start = time.perf_counter()
    nfail = 0
    f = open(a.out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        w.writeheader()
        f.flush()
    wall_by_n, cnt_by_n = {}, {}
    with Pool(a.jobs) as pool:
        for i, row in enumerate(pool.imap_unordered(_run_one, payload, chunksize=1), 1):
            w.writerow(row)
            f.flush()
            if str(row["status"]).startswith("FAILED"):
                nfail += 1
                print("!! %s %s -> %s" % (row["point"], row["seed"], row["status"]))
            N = row.get("N", 0)
            remain[N] = remain.get(N, 0) - 1
            if row.get("wall", "") != "":
                n_ = cnt_by_n.get(N, 0)
                wall_by_n[N] = (wall_by_n.get(N, 0.0) * n_ + row["wall"]) / (n_ + 1)
                cnt_by_n[N] = n_ + 1
            if i % 5 == 0 or i == total:
                el = time.perf_counter() - t_start
                gm = (sum(wall_by_n.values()) / len(wall_by_n)) if wall_by_n else 1.0
                eta = sum(max(0, c) * wall_by_n.get(k, gm) for k, c in remain.items())
                eta /= max(1, a.jobs)
                print("%5d/%d %8.0fs eta %8.0fs (%.2fh) fail %d N=%s evals=%s wall=%.1fs viol=%s"
                      % (i, total, el, eta, eta / 3600.0, nfail, N,
                         row.get("evals", "?"), row["wall"] if row["wall"] != "" else -1,
                         row.get("viol", "?")))
                sys.stdout.flush()
    f.close()
    print("done: %d rows, %d failed, %.1f min"
          % (total, nfail, (time.perf_counter() - t_start) / 60.0))
    return 0


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
