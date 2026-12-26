# -*- coding: utf-8 -*-
"""Fourth round: M1 (gate fix on all six rules) + M2 (SA at a matched budget).

    python run_plan.py --list                  # show the plan and the ETA
    python run_plan.py --jobs 12               # stages 1-7, resumable
    python run_plan.py --jobs 12 --with-sa-retr   # also stage 8 (doubles the run)
    python run_plan.py --only m1_spt           # one stage

Why the two blocks are independent
---------------------------------
M1 changes only the *gate* of an existing rule and runs ONE DES per instance
(no search).  M2 runs a simulated-annealing search over piece permutations,
using the same dispatcher and the same instances, with a per-instance budget of
`evals` taken from osra_evals.csv.  Neither reads the other's output, they share
no random stream, and each writes its own CSV.  Order does not matter.

Stage list
----------
  m1_mwkr .. m1_rnd   six rules x retrieve-first gate, guard on     ~1 h  core-h total
  sa                  SA, official gate, matched budget             ~115 core-h
  sa_retr (optional)  SA, retrieve-first gate, matched budget       ~115 core-h

Every stage appends one row per instance and flushes it; re-running the same
command resumes from the CSV.
"""
import argparse
import csv
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASES = ["mwkr", "spt", "lpt", "fcfs", "deadline", "rnd"]

STAGES = [dict(name="m1_%s" % b, out="results_m1_%s.csv" % b, runner="run_rollout3.py",
               core_h=0.17, why="M1: %s + retrieve-first gate" % b.upper(),
               args=["--base", b, "--gate", "retr", "--guard"])
          for b in BASES]
STAGES += [
    dict(name="sa", out="results_sa_budget.csv", runner="sa_budget.py",
         core_h=115.0, why="M2: SA, official gate, matched evals",
         args=["--gate", "thresh"]),
    dict(name="sa_retr", out="results_sa_budget_retr.csv", runner="sa_budget.py",
         core_h=115.0, why="M2b: SA, retrieve-first gate, matched evals",
         args=["--gate", "retr"], optional=True),
]


def n_expected(instances):
    p = os.path.join(instances, "manifest.csv")
    if not os.path.exists(p):
        return None
    return sum(1 for _ in csv.DictReader(open(p, encoding="utf-8-sig")))


def n_ok(path):
    if not os.path.exists(path):
        return 0
    try:
        return sum(1 for r in csv.DictReader(open(path, encoding="utf-8-sig"))
                   if not str(r.get("status", "OK")).startswith("FAILED"))
    except Exception:                              # noqa: BLE001
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--instances", default="instances_all")
    ap.add_argument("--only", default="")
    ap.add_argument("--with-sa-retr", action="store_true",
                    help="also run M2b (SA with the retrieve-first gate)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiply the matched SA budget (0.5 = half of OSRA)")
    ap.add_argument("--max-budget", type=int, default=0)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    stages = [s for s in STAGES if not (s.get("optional") and not a.with_sa_retr)]
    exp = n_expected(a.instances)
    core_h = sum(s["core_h"] * (a.scale if s["runner"] == "sa_budget.py" else 1.0)
                 for s in stages)
    print("instances: %s   expected rows per stage: %s" % (a.instances, exp))
    print("%-11s %-30s %6s %8s %8s  %s"
          % ("stage", "output", "have", "need", "core-h", "what"))
    for s in stages:
        ch = s["core_h"] * (a.scale if s["runner"] == "sa_budget.py" else 1.0)
        print("%-11s %-30s %6d %8s %8.1f  %s"
              % (s["name"], s["out"], n_ok(s["out"]), exp or "?", ch, s["why"]))
    print("total ~%.0f core-hours -> on %d workers about %.1f h (this machine's"
          " per-core speed; a faster box scales down)"
          % (core_h, a.jobs, core_h / max(1, a.jobs)))
    if a.list:
        return 0

    todo = [s for s in stages if not a.only or a.only == s["name"]]
    if a.only and not todo:
        print("unknown stage %r" % a.only)
        return 2
    t0 = time.perf_counter()
    for s in todo:
        have = n_ok(s["out"])
        if exp and have >= exp:
            print("\n[%s] already complete (%d rows) -> skip" % (s["name"], have))
            continue
        cmd = [sys.executable, os.path.join(HERE, s["runner"]),
               "--instances", a.instances, "--jobs", str(a.jobs),
               "--order", "big", "--out", s["out"]] + s["args"]
        if s["runner"] == "sa_budget.py":
            cmd += ["--scale", str(a.scale)]
            if a.max_budget:
                cmd += ["--max-budget", str(a.max_budget)]
        print("\n[%s] %s" % (s["name"], " ".join(cmd)))
        if a.dry_run:
            continue
        sys.stdout.flush()
        r = subprocess.call(cmd)
        print("[%s] exit %d, rows %d" % (s["name"], r, n_ok(s["out"])))
        if r != 0:
            print("stage failed, stopping")
            return r
    print("\nplan finished in %.1f min" % ((time.perf_counter() - t0) / 60.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
