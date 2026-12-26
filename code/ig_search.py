# -*- coding: utf-8 -*-
"""Supplementary experiment 2: iterated-greedy (insertion) search, budget-matched.

The paper currently has one search baseline (SA with swap moves, 447 DES on
average).  A single point cannot support the claim "the search axis is
saturated", and SA's anytime curve is still descending under retrieve-first --
so the honest question is whether a *different, better* neighbourhood helps at
the same budget, or whether the budget itself is the binding constraint.

This runner answers it with the standard alternative: destruction + greedy
re-insertion (IG).  Because every candidate costs one DES, the reconstruction is
evaluated on a sampled set of insertion positions (--cand) instead of all N.

Design (deliberately identical to `sa_budget.py` except the move):
  start    : MWKR priority order under the *same* gate
  move     : remove d pieces, re-insert each at the best of (cand+1) positions
  accept   : strict improvement only (classic IG acceptance)
  budget   : OSRA's per-instance evaluation count (--budget-table), same as SA
  gate     : retrieve-first (--gate retr, default) or official 0.5B
  ties     : the shared per-instance key, as everywhere else

Usage (from the folder that contains `instances_all/` and `osra_evals.csv`):
    python ig_search.py --out results_ig_retr.csv --gate retr --jobs 12
    python ig_search.py --scale 4 --out results_ig_retr_x4.csv   # budget study
    python ig_search.py --limit 3 --out smoke.csv                 # smoke test
Resumes by (point, seed) if --out exists.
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
from run_rollout3 import (Inst, gate_threshold,            # noqa: E402
                          gate_never_store)
from sa_budget import _mwkr_policy, _rank_policy           # noqa: E402

CKPTS = (50, 100, 200, 400, 800, 1600)

FIELDS = ["point", "seed", "design", "N", "n", "k", "m", "K", "kappa", "B", "nf",
          "algo", "gate", "destroy", "cand", "budget", "evals", "n_accept",
          "n_iter", "cmax_mwkr", "cmax_start", "start_eq_mwkr", "cmax_ig",
          "best_50", "best_100", "best_200", "best_400", "best_800", "best_1600",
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


def _run_one(args):
    (path, point, seed, gate_name, budget, destroy, cand, do_verify) = args
    t0 = time.perf_counter()
    try:
        d = json.load(open(path, encoding="utf-8"))
        inst = Inst(d)
        pieces = inst.pieces()
        N = len(pieces)
        key = {p: random.Random(seed * 100003 + i).random()
               for i, p in enumerate(pieces)}
        gate = gate_never_store if gate_name == "retr" else gate_threshold

        def evaluate(seq):
            rank = {p: k for k, p in enumerate(seq)}
            dec = Decoder(inst, pol=_rank_policy(rank, gate), key=key)
            return dec.run()["Cmax"]

        # reference column: MWKR with the official gate (not counted)
        dec0 = Decoder(inst, pol=_mwkr_policy(gate_threshold), key=key)
        cmax_mwkr = dec0.run()["Cmax"]

        # start: MWKR order under this gate
        tau = dec0._tau()
        seq = sorted(pieces, key=lambda p: (-tau[p[2]], p))
        cur = evaluate(seq)
        start = cur
        n_eval = 1
        best, best_seq = cur, list(seq)
        n_acc = n_iter = 0
        best_at = {}
        ck = [c for c in CKPTS if c <= budget]
        ci = 0
        while ci < len(ck) and n_eval >= ck[ci]:
            best_at["best_%d" % ck[ci]] = best
            ci += 1

        rng = random.Random(seed * 7919 + 13)
        d_eff = max(1, min(destroy, N - 1))
        step = d_eff * (cand + 1)
        while n_eval + step <= budget + 1:
            n_iter += 1
            idxs = sorted(rng.sample(range(N), d_eff))
            removed = [(k, seq[k]) for k in idxs]
            rset = set(p for _, p in removed)
            short = [p for p in seq if p not in rset]
            val = None
            for t, (orig, p) in enumerate(removed):
                rest = [q for _, q in removed[t + 1:]]
                proj = min(len(short), orig)
                pos_set = {proj}
                target = min(cand + 1, len(short) + 1)
                tries = 0
                while len(pos_set) < target and tries < 200:
                    pos_set.add(rng.randrange(len(short) + 1))
                    tries += 1
                best_pos, best_val = None, None
                for pos in sorted(pos_set):
                    trial = short[:pos] + [p] + short[pos:] + rest
                    v = evaluate(trial)
                    n_eval += 1
                    if best_val is None or v < best_val - 1e-12:
                        best_pos, best_val = pos, v
                short = short[:best_pos] + [p] + short[best_pos:]
                val = best_val
                while ci < len(ck) and n_eval >= ck[ci]:
                    best_at["best_%d" % ck[ci]] = best
                    ci += 1
            if val is not None and val < cur - 1e-12:
                seq, cur = short, val
                n_acc += 1
                if val < best - 1e-12:
                    best, best_seq = val, list(short)

        while ci < len(ck):
            best_at["best_%d" % ck[ci]] = best
            ci += 1

        final = Decoder(inst, pol=_rank_policy(
            {p: k for k, p in enumerate(best_seq)}, gate), key=key).run()
        viol = len(check(inst, final)) if do_verify else 0

        row = dict(point=point, seed=seed, design=point.split("-")[0],
                   N=d["N"], n=d["n"], k=len(d["d"][0]), m=d["m"], K=d["K"],
                   kappa=d["kappa"], B=d["B"], nf=d["nf"],
                   algo="IG", gate=gate_name, destroy=d_eff, cand=cand,
                   budget=budget, evals=n_eval, n_accept=n_acc, n_iter=n_iter,
                   cmax_mwkr=cmax_mwkr, cmax_start=start,
                   start_eq_mwkr=int(abs(start - cmax_mwkr) <= 1e-9),
                   cmax_ig=final["Cmax"], viol=viol,
                   wall=time.perf_counter() - t0, status="OK")
        for c in CKPTS:
            row["best_%d" % c] = best_at.get("best_%d" % c, "")
        for k2 in MET:
            row[k2] = final.get(k2, "")
        return row
    except Exception as e:                                   # noqa: BLE001
        return dict(point=point, seed=seed, design=point.split("-")[0],
                    algo="IG", gate=gate_name, budget=budget,
                    wall=time.perf_counter() - t0,
                    status="FAILED_%s: %s" % (type(e).__name__, str(e)[:120]))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="IG with a matched DES budget")
    ap.add_argument("--instances", default="instances_all")
    ap.add_argument("--out", default="results_ig_retr.csv")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--gate", choices=["thresh", "retr"], default="retr")
    ap.add_argument("--budget-table", default="osra_evals.csv")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--default-budget", type=int, default=450)
    ap.add_argument("--max-budget", type=int, default=0)
    ap.add_argument("--destroy", type=int, default=2)
    ap.add_argument("--cand", type=int, default=8)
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
    man = os.path.join(root, "manifest.csv")
    if not os.path.exists(man):
        print("no manifest.csv in %s" % os.path.abspath(root))
        return 2
    rows = list(csv.DictReader(open(man, encoding="utf-8-sig")))
    budget, dflt = load_budget(a.budget_table, a.scale, a.default_budget,
                               a.max_budget)
    if not budget:
        print("!! no budget table (%s); using %d evals for every instance"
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
    tot = sum(t[3] for t in tasks)
    print("IG gate=%s jobs=%d tasks=%d evals=%d destroy=%d cand=%d"
          % (a.gate, a.jobs, len(tasks), tot, a.destroy, a.cand))
    if not tasks:
        print("nothing to do")
        return 0

    payload = [(t[0], t[1], t[2], a.gate, t[3], a.destroy, a.cand,
                not a.no_verify) for t in tasks]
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
                el = time.perf_counter() - t0
                print("%5d/%d %7.1fs eta %7.1fs (%.2fh) fail %d N=%s ig=%s base=%s"
                      % (i, len(tasks), el, el / i * (len(tasks) - i),
                         el / i * (len(tasks) - i) / 3600.0, nfail,
                         row.get("N", "?"), row.get("cmax_ig", "?"),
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
