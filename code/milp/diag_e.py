# -*- coding: utf-8 -*-
"""Locate the degenerate (29c) pair and test how much of the start is needed.

    python diag_e.py <instance.json> [--tl 120]

It prints the pieces with p[a]-q[a] == B (the pair that (29d) cannot count),
then solves three restrictions:

  A  only the timestamps fixed          (ranks free)
  B  timestamps + p/q/beta/delta fixed  (e free)
  C  everything fixed                   (what phase 1 does today)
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

EPS = 1e-9


def main(argv):
    path = argv[1]
    tl = 120.0
    if "--tl" in argv:
        tl = float(argv[argv.index("--tl") + 1])
    with open(path, encoding="utf-8") as f:
        inst = M.inst_from_json(json.load(f))
    sp, maps = M.build(inst, lb_rows=True)
    fix, des, meta = milp_start.start_fix(inst, sp, maps)
    name2i = {nm: i for i, nm in enumerate(sp.names)}
    g = lambda nm: fix[name2i[nm]]                      # noqa: E731
    N = len(maps["P"])
    B = min(inst.B, N)
    CS = [g("CS[%d]" % a) for a in range(N)]
    SL = [g("SL[%d]" % a) for a in range(N)]
    p = [g("p[%d]" % a) for a in range(N)]
    q = [g("q[%d]" % a) for a in range(N)]
    SS = [g("SS[%d]" % a) for a in range(N)]
    SA = [g("SA[%d]" % a) for a in range(N)]
    CA = [g("CA[%d]" % a) for a in range(N)]
    print("%s  N=%d B=%d  DES Cmax=%.1f  e_pairs=%d (needs %d)"
          % (os.path.basename(path), N, B, des, meta["e_pairs"], N - B))
    deg = [a for a in range(N) if p[a] - q[a] == B]
    print("degenerate p-q == B: %d piece(s)" % len(deg))
    for a in deg[:5]:
        print("   a=%3d  piece=%s  SS=%.1f CS=%.1f SL=%.1f SA=%.1f CA=%.1f"
              % (a, maps["P"][a], SS[a], CS[a], SL[a], SA[a], CA[a]))
    # occupancy of the buffer in (CS, SL) with capacity B
    ev = []
    for a in range(N):
        ev.append((CS[a], 1))
        ev.append((SL[a], -1))
    ev.sort(key=lambda t: (t[0], t[1]))
    occ = mx = 0
    for t, d in ev:
        occ += d
        mx = max(mx, occ)
    print("buffer occupancy from the fixed times: max %d (capacity %d)"
          % (mx, B))
    if deg:
        a = deg[0]
        print("if (29d) also counted a==b, the count would be %d"
              % (meta["e_pairs"] + len(deg)))

    tests = ["A", "B", "C"]
    for t in tests:
        if t == "A":
            sub = {i: v for i, v in fix.items()
                   if sp.names[i].split("[")[0] in
                   ("SS", "CS", "SL", "CL", "SU", "CU", "SA", "CA", "Cmax")}
        elif t == "B":
            sub = {i: v for i, v in fix.items()
                   if sp.names[i].split("[")[0] in
                   ("SS", "CS", "SL", "CL", "SU", "CU", "SA", "CA", "Cmax",
                    "p", "q", "beta", "delta")}
        else:
            sub = fix
        t0 = time.time()
        r = S.solve_fixed(sp, sub, time_limit=tl)
        print("  %s: %-16s obj=%-10s %5.1fs  (%d vars fixed)"
              % (t, r["status"],
                 ("%.1f" % r["obj"]) if r["obj"] is not None else "-",
                 time.time() - t0, len(sub)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
