# -*- coding: utf-8 -*-
"""Local self-test of the 2026-11-29a patch.

    python selftest.py [instance.json ...]

Works with either backend (Gurobi on the server, HiGHS locally).

For each instance it checks the three things the patch is supposed to fix:

  A. the (LB) rows lift the root relaxation to the analytic bound;
  B. the DES starting point is accepted by the model -- fixing those variables
     turns "no feasible point in minutes" into a feasible point in seconds;
  C. the resulting schedule passes the independent verifier and its Cmax equals
     the DES value.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import milp_v2 as M                                     # noqa: E402
import milp_start                                       # noqa: E402
import solver as S                                      # noqa: E402
from verify import check                                # noqa: E402


def main(argv):
    print(S.describe())
    if S.backend() == "?":
        return 2
    files = argv[1:] or [
        os.path.join(HERE, "instances_all",
                     "S1-04__n5-k2-m4-K1-u0-B12-nf1-M-x2-s2.json"),
        os.path.join(HERE, "instances_all",
                     "S1-00__n5-k2-m1-K1-u0-B1-nf1-U-x1-s0.json"),
    ]
    print("%-34s %5s %8s %8s %8s %8s %8s %6s"
          % ("instance", "N", "LP", "LP+LB", "LB", "DES", "phase1", "viol"))
    print("-" * 96)
    bad = 0
    for path in files:
        if not os.path.exists(path):
            print("missing", path)
            continue
        o = json.load(open(path, encoding="utf-8"))
        inst = M.inst_from_json(o)
        sp0, maps0 = M.build(inst, lb_rows=False)
        r0 = S.lp(sp0, time_limit=120.0)
        lp0 = r0["obj"]
        del sp0, maps0
        sp, maps = M.build(inst, lb_rows=True)
        r1 = S.lp(sp, time_limit=120.0)
        lp1 = r1["obj"]
        lbs = maps["lb"]
        t = time.time()
        fix, des_cmax, meta = milp_start.start_fix(inst, sp, maps)
        r = S.solve_fixed(sp, fix, time_limit=120.0)
        dt = time.time() - t
        viol = ""
        ok = "?"
        if r["x"] is not None:
            sch = M.schedule_from_solution(sp, maps, r["x"], inst)
            viol = len(check(inst, sch))
            ok = "OK" if abs(sch["Cmax"] - des_cmax) < 1e-6 else "CMAX_DIFF"
            if viol or ok != "OK":
                bad += 1
        else:
            viol = "-"
            ok = r["status"]
            bad += 1
        print("%-34s %5d %8s %8s %8.1f %8.1f %6.1fs %6s  %s"
              % (os.path.basename(path)[:34], len(inst.pieces()),
                 ("%.1f" % lp0) if lp0 is not None else "-",
                 ("%.1f" % lp1) if lp1 is not None else "-",
                 lbs["lb"], des_cmax, dt, viol, ok))
        if lp1 is not None and lp1 + 1e-6 < lbs["lb"]:
            print("   !! LP+LB below a valid bound -- the rows are not active")
            bad += 1
        del sp, maps
    print("-" * 96)
    print("%d problem(s)" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
