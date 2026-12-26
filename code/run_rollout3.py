# -*- coding: utf-8 -*-
"""Round-2 runner: OSRA with the incumbent start, the guard, and the A5 control.

    # the method (V3): incumbent = best of the six rules, rollout, guard
    python run_rollout2.py --base best6 --guard --out results_v2_best6.csv

    # A5: same number of gate decisions, no lookahead (coin flip)
    python run_rollout2.py --base mwkr --gate random --out results_a5_random.csv

Columns added relative to round 1: base_algo, cmax_base, cmax_rollout,
guard_used.  `cmax` is the *final* value (what the method returns).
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
sys.path.insert(0, HERE)

from des import Decoder                                  # noqa: E402
from verify import check                                 # noqa: E402
from rollout import RDDecoder                            # noqa: E402

FIELDS = ["point", "seed", "design", "N", "n", "k", "m", "K", "kappa", "B", "nf",
          "algo", "depth", "base_algo", "gate", "guard",
          "cmax", "cmax_base", "cmax_rollout", "guard_used",
          "viol", "block", "starve",
          "util_line", "util_robot", "util_fa", "util_station",
          "util_agv", "util_agv_max", "agv_trips",
          "store_peak", "store_mean", "store_p95", "store_p99",
          "slot_peak", "slot_mean", "turnover", "turnover_max", "throughput",
          "decisions", "evals", "wall", "status"]


# --------------------------------------------------------------------- data
class Inst:
    def __init__(self, d):
        self.name = d["name"]
        self.n = d["n"]
        self.Q = list(d["Q"])
        self.d = d["d"]
        self.tS = d["tS"]
        self.tL = d["tL"]
        self.tU = d["tU"]
        self.tA = d["tA"]
        self.tF = d["tF"]
        self.B = d["B"]
        self.U = d["kappa"]
        self.m = d["m"]
        self.nf = d["nf"]
        self.Pre = d["Pre"]
        self.K = d["K"]

    def k(self):
        return len(self.d[0])

    def pieces(self):
        out = []
        for i in range(self.n):
            for h in range(self.Q[i]):
                for j in range(self.k()):
                    for g in range(self.d[i][j]):
                        out.append((i, h, j, g))
        return out

    def jobs(self):
        return [(i, h, j) for i in range(self.n) for h in range(self.Q[i])
                for j in range(self.k())]

    def horizon(self):
        H = 0.0
        for (i, h, j, g) in self.pieces():
            H += max(self.tS[i][j]) + self.tL[i][j] + self.tU[i][j] + self.tA[i][j]
        for (i, h, j) in self.jobs():
            H += self.d[i][j] * max(self.tF[i][j])
        return H + 1.0


# ------------------------------------------------------------------- rules
class Policy:
    def __init__(self, name, seq, pick_ret, pick_store, gate):
        self.name = name
        self.seq = seq
        self.pick_ret = pick_ret
        self.pick_store = pick_store
        self.gate = gate

    def __repr__(self):
        return self.name


def _tau(dec):
    return dec._tau()


def key_tau_desc(dec, p):
    return -_tau(dec)[p[2]]


def key_ts(dec, p):
    return dec.inst.tS[p[0]][p[2]][0]


def key_index(dec, p):
    return (p[0], p[2], p[3])


def key_rand(dec, p):
    return dec.key[p]


def pick_max_tau(dec, c):
    tau = _tau(dec)
    return max(c, key=lambda p: (tau[p[2]], -p[0], -p[2], -p[3]))


def pick_min_ts(dec, c):
    return min(c, key=lambda p: (dec.inst.tS[p[0]][p[2]][0], p))


def pick_min_slack(dec, c):
    return min(c, key=lambda p: (dec.win["lst_su"][p], p))


def pick_earliest(dec, c):
    return min(c, key=lambda p: (dec.T[p].get("CS", 0.0), p))


def pick_rand(dec, c):
    return min(c, key=lambda p: (dec.key[p], p))


def gate_threshold(dec, st, rt):
    return len(dec.buffer) >= 0.5 * dec.inst.B


def gate_deadline(dec, st, rt):
    best = pick_min_slack(dec, rt)
    return dec._time_to_fill() < dec.win["lst_su"][best] - dec.t


def gate_random(dec, st, rt):
    return dec.rng.random() < dec.store_p


def make_gate_w(w):
    """store only when the buffer is at least w*B full (w=0.5 is the official rule)"""
    def g(dec, st, rt):
        return len(dec.buffer) >= w * dec.inst.B
    return g


def gate_slot(dec, st, rt):
    """kappa-aware: store only when every station slot is taken.

    kappa >= 1 : a free slot means the AGV can be fed -> retrieve.
    kappa == 0 : a retrieval candidate already implies an AGV is waiting
                 (rigid handover), so never make it wait -> retrieve.
    """
    if dec.inst.U >= 1:
        return len(dec.slots) >= dec.inst.U
    return False


def gate_slot_buf(dec, st, rt):
    """retrieve while a slot is free, but not when the buffer is already full."""
    if len(dec.buffer) >= dec.inst.B:
        return True
    return gate_slot(dec, st, rt)


def gate_never_store(dec, st, rt):
    return False


def make_gate_reserve(R):
    """reserve rule: store only when more than R pieces are ready to be retrieved.

    R = 0    -> store whenever both actions are feasible  (= the worst extreme)
    R large  -> never store while a retrieval is feasible  (= retrieve-first)
    The parameter is the number of ready pieces we insist on keeping as a
    buffer against AGV starvation before spending robot time on storage.
    """
    def g(dec, st, rt):
        return len(rt) > R
    return g


RULE_NAMES = ["MWKR", "SPT", "LPT", "FCFS", "DEADLINE", "RND"]


def rule_policies():
    """Identical to bench2.policy_set() -- the six official rules."""
    return [
        Policy("MWKR", key_tau_desc, pick_max_tau, pick_max_tau, gate_threshold),
        Policy("SPT", key_ts, pick_min_ts, pick_min_ts, gate_threshold),
        Policy("LPT", lambda d, p: -key_ts(d, p), pick_min_ts, pick_min_ts,
               gate_threshold),
        Policy("FCFS", key_index, pick_earliest, pick_earliest, gate_threshold),
        Policy("DEADLINE", key_tau_desc, pick_min_slack, pick_max_tau, gate_deadline),
        Policy("RND", key_rand, pick_rand, pick_rand, gate_threshold),
    ]


def with_random_gate(pol):
    return Policy(pol.name + "+R", pol.seq, pol.pick_ret, pol.pick_store,
                  gate_random)


# ------------------------------------------------------------------ worker
def _run_one(args):
    (path, point, seed, base_name, gate_mode, depth, do_verify, guard,
     rng_off, wv, store_p, rv) = args
    t0 = time.perf_counter()
    try:
        d = json.load(open(path, encoding="utf-8"))
        inst = Inst(d)
        key = {p: random.Random(seed * 100003 + i).random()
               for i, p in enumerate(inst.pieces())}
        pols = rule_policies()

        # ---- 1. the base (and, for best6, the selection among the six)
        if base_name == "best6":
            cand = []
            for pol in pols:
                s0 = RDDecoder(inst, pol=pol, depth=0, key=key).run()
                cand.append((s0["Cmax"], pol.name, pol, s0))
            base_cmax, base_algo, base_pol, base_sched = min(
                cand, key=lambda x: x[0])
        else:
            base_pol = [p for p in pols if p.name == base_name.upper()][0]
            base_sched = RDDecoder(inst, pol=base_pol, depth=0, key=key).run()
            base_cmax = base_sched["Cmax"]
            base_algo = base_pol.name

        # ---- 2. the gate policy
        dec_store_p = None
        if gate_mode == "w":
            pol2 = Policy(base_pol.name + "@w%g" % wv, base_pol.seq, base_pol.pick_ret,
                          base_pol.pick_store, make_gate_w(wv))
            dec = RDDecoder(inst, pol=pol2, depth=0, key=key)
            s = dec.run()
        elif gate_mode in ("slot", "slotbuf", "retr", "reserve"):
            gf = {"slot": gate_slot, "slotbuf": gate_slot_buf,
                  "retr": gate_never_store,
                  "reserve": make_gate_reserve(rv)}[gate_mode]
            pol2 = Policy(base_pol.name + "@" + gate_mode, base_pol.seq,
                          base_pol.pick_ret, base_pol.pick_store, gf)
            dec = RDDecoder(inst, pol=pol2, depth=0, key=key)
            s = dec.run()
        elif gate_mode == "random":
            pol2 = with_random_gate(base_pol)
            dec = RDDecoder(inst, pol=pol2, depth=0, key=key,
                            seed=seed + 7 + 1000 * rng_off)
            dec.store_p = store_p
            s = dec.run()
        else:
            dec = RDDecoder(inst, pol=base_pol, depth=depth, key=key)
            s = dec.run()
        roll_cmax = s["Cmax"]

        # ---- 3. the guard
        used = bool(guard and base_cmax <= roll_cmax + 1e-9)
        final_cmax = base_cmax if used else roll_cmax
        sched = base_sched if used else s
        viol = len(check(inst, sched)) if do_verify else 0

        row = dict(point=point, seed=seed, design=point.split("-")[0],
                   N=d["N"], n=d["n"], k=len(d["d"][0]), m=d["m"], K=d["K"],
                   kappa=d["kappa"], B=d["B"], nf=d["nf"],
                   algo=("RAND" if gate_mode == "random"
                         else "RES%d" % rv if gate_mode == "reserve"
                         else "W" if gate_mode == "w"
                         else ("OSRA" if depth else "BASE")),
                   depth=depth, base_algo=base_algo, gate=gate_mode,
                   guard=int(bool(guard)), cmax=final_cmax,
                   cmax_base=base_cmax, cmax_rollout=roll_cmax,
                   guard_used=int(used), viol=viol,
                   decisions=dec.n_decision,
                   evals=(2 * dec.n_decision if gate_mode != "random" else 0),
                   wall=time.perf_counter() - t0, status="OK")
        for k2 in ("block", "starve", "util_line", "util_robot", "util_fa",
                   "util_station", "util_agv", "util_agv_max", "agv_trips",
                   "store_peak", "store_mean", "store_p95", "store_p99",
                   "slot_peak", "slot_mean", "turnover", "turnover_max",
                   "throughput"):
            row[k2] = sched.get(k2, "")
        return row
    except Exception as e:                       # noqa: BLE001
        return dict(point=point, seed=seed, design=point.split("-")[0],
                    algo="?", base_algo=base_name, gate=gate_mode,
                    guard=int(bool(guard)), cmax="", cmax_base="",
                    cmax_rollout="", guard_used="", viol="", decisions="",
                    evals="", wall=time.perf_counter() - t0,
                    status="FAILED_%s: %s" % (type(e).__name__, str(e)[:120]))


# -------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="OSRA round 2")
    ap.add_argument("--instances", default="instances_all")
    ap.add_argument("--out", default="results_r2.csv")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--base", default="best6",
                    help="mwkr|spt|lpt|fcfs|deadline|rnd|best6 (default best6)")
    ap.add_argument("--gate", default="thresh",
                    choices=["thresh", "random", "w", "slot", "slotbuf", "retr",
                             "reserve"])
    ap.add_argument("--r", type=int, default=999,
                    help="reserve of ready pieces for --gate reserve "
                         "(0 = always store, 999 = retrieve-first)")
    ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--guard", action="store_true",
                    help="return min(base, rollout)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--design", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--min-N", type=int, default=0)
    ap.add_argument("--max-N", type=int, default=0)
    ap.add_argument("--order", choices=["small", "big"], default="big")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--p", type=float, default=0.5,
                    help="store probability for --gate random")
    ap.add_argument("--w", type=float, default=0.5,
                    help="threshold ratio for --gate w")
    ap.add_argument("--rng-offset", type=int, default=0,
                    help="shift the random-gate stream (multi-start)")
    ap.add_argument("--fresh", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.gate == "random" and a.depth != 0:
        print("note: --gate random forces --depth 0 (no lookahead)")
        a.depth = 0
    root = a.instances
    man_path = os.path.join(root, "manifest.csv")
    if not os.path.exists(man_path):
        print("no manifest.csv in %s" % os.path.abspath(root))
        return 2
    rows = list(csv.DictReader(open(man_path, encoding="utf-8-sig")))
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
        print("resume: %d rows in %s" % (len(old), a.out))
    tasks = [t for t in tasks if (t[1], t[2]) not in done]
    njson = {t[0]: json.load(open(t[0], encoding="utf-8"))["N"] for t in tasks}
    if a.min_N:
        tasks = [t for t in tasks if njson[t[0]] >= a.min_N]
    if a.max_N:
        tasks = [t for t in tasks if njson[t[0]] <= a.max_N]
    tasks.sort(key=lambda t: ((-1 if a.order == "big" else 1) * njson[t[0]],
                              t[2]))
    if a.limit:
        tasks = tasks[:a.limit]
    total = len(tasks)
    print("base=%s gate=%s depth=%d guard=%s  tasks=%d jobs=%d"
          % (a.base, a.gate, a.depth, a.guard, total, a.jobs))
    if total == 0:
        print("nothing to do")
        return 0

    payload = [(t[0], t[1], t[2], a.base, a.gate, a.depth,
                not a.no_verify, a.guard, a.rng_offset, a.w, a.p, a.r) for t in tasks]
    wall_by_n, cnt_by_n, remain = {}, {}, {}
    for t in tasks:
        remain[njson[t[0]]] = remain.get(njson[t[0]], 0) + 1
    t_start = time.perf_counter()
    nfail = nguard = 0
    f = open(a.out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        w.writeheader()
        f.flush()
    with Pool(a.jobs) as pool:
        for i, row in enumerate(pool.imap_unordered(_run_one, payload, chunksize=1), 1):
            w.writerow(row)
            f.flush()
            if str(row["status"]).startswith("FAILED"):
                nfail += 1
                print("!! %s %s -> %s" % (row["point"], row["seed"], row["status"]))
            if row.get("guard_used") not in ("", None):
                nguard += int(row["guard_used"])
            N = row.get("N", 0)
            remain[N] = remain.get(N, 0) - 1
            if row["wall"] != "":
                n_ = cnt_by_n.get(N, 0)
                wall_by_n[N] = (wall_by_n.get(N, 0.0) * n_ + row["wall"]) / (n_ + 1)
                cnt_by_n[N] = n_ + 1
            if i % 10 == 0 or i == total:
                el = time.perf_counter() - t_start
                gm = (sum(wall_by_n.values()) / len(wall_by_n)) if wall_by_n else 1.0
                eta = sum(max(0, c) * wall_by_n.get(k, gm) for k, c in remain.items())
                eta /= max(1, a.jobs)
                print("%5d/%d %7.0fs eta %7.0fs (%.1fh) fail %d guard %d N=%s wall=%.1fs viol=%s"
                      % (i, total, el, eta, eta / 3600.0, nfail, nguard, N,
                         row["wall"] if row["wall"] != "" else -1, row["viol"]))
                sys.stdout.flush()
    f.close()
    print("done: %d rows, %d failed, guard used %d, %.1f min"
          % (total, nfail, nguard, (time.perf_counter() - t_start) / 60.0))
    return 0


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
