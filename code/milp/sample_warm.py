# -*- coding: utf-8 -*-
"""How often does the DES starting point work?  Sample over the instance set.

    python sample_warm.py [--n 24] [--max-N 200] [--seed 1]
"""
import argparse
import csv
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import milp_v2 as M                                     # noqa: E402
import milp_start                                       # noqa: E402
import solver as S                                      # noqa: E402
from verify import check                                # noqa: E402


def try_one(path):
    o = json.load(open(path, encoding="utf-8"))
    inst = M.inst_from_json(o)
    sp, maps = M.build(inst, lb_rows=True)
    fix, des, meta = milp_start.start_fix(inst, sp, maps)
    r = S.solve_fixed(sp, fix, time_limit=90.0)
    viol = None
    if r["x"] is not None:
        sch = M.schedule_from_solution(sp, maps, r["x"], inst)
        viol = len(check(inst, sch))
    return r["status"], r["obj"], des, viol, meta["e_pairs"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="instances_all")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--max-N", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    print(S.describe())
    S.require()
    man = os.path.join(a.dir, "manifest.csv")
    if os.path.exists(man):
        rows = list(csv.DictReader(open(man, encoding="utf-8-sig")))
        pool = [(r["point"], r["instance"], int(r["N"])) for r in rows
                if int(r["N"]) <= a.max_N]
    else:
        pool = [(f, f[:-5], 0) for f in sorted(os.listdir(a.dir)) if f.endswith(".json")]
    # stratified: spread over the design points
    by_pt = {}
    for pt, inst, N in pool:
        by_pt.setdefault(pt, []).append((inst, N))
    pts = sorted(by_pt)
    rnd = random.Random(a.seed)
    rnd.shuffle(pts)
    sel = []
    for pt in pts:
        if len(sel) >= a.n:
            break
        sel.append(rnd.choice(by_pt[pt]))
    print("%-42s %5s %-14s %8s %8s %6s"
          % ("instance", "N", "status", "obj", "DES", "viol"))
    ok = 0
    for inst, N in sel:
        path = os.path.join(a.dir, inst + ".json")
        t = time.time()
        try:
            st, obj, des, viol, ne = try_one(path)
        except Exception as e:                        # noqa: BLE001
            print("%-42s %5d EXC %s" % (inst[:42], N, e))
            continue
        good = obj is not None and viol == 0
        ok += bool(good)
        print("%-42s %5d %-14s %8s %8.1f %6s  %s %.1fs"
              % (inst[:42], N, st, ("%.1f" % obj) if obj is not None else "-",
                 des, viol, "OK" if good else "FAIL", time.time() - t), flush=True)
    print("%d/%d worked" % (ok, len(sel)))
    return 0 if ok == len(sel) else 1


if __name__ == "__main__":
    sys.exit(main())
