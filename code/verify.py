# -*- coding: utf-8 -*-
"""Independent feasibility checker for AHFSP-HSDR schedules.

It does NOT use the p/q/e position variables of the MILP: the shared-buffer
capacity is verified directly by counting pieces inside the buffer over time.
Any schedule -- from the MILP, from the DES, or hand-written -- can be checked.

All exclusivity / capacity checks are sweep-line (O(n log n)) rather than
pairwise (O(n^2)); the pairwise version needed 25 s on a 1220-piece instance.
"""
import bisect


TOL = 1e-4


def _sweep(iv, cap, label, bad):
    """Interval capacity check on closed-open intervals [a, b).

    Times are rounded to 1e-6 before sorting: a MILP solution can leave an
    end point 1e-9 above the next start point, which is numeric noise rather
    than a real overlap.  Departures are processed before arrivals at equal
    times, so [a,b) and [b,c) do not overlap.
    """
    ev = []
    half = TOL / 2.0
    for (a, b, obj) in iv:
        if b < a - TOL:
            bad.append("%s: negative interval for %s" % (label, obj))
            continue
        # shrink both ends by TOL/2: a MILP solver reports times that satisfy
        # x >= y only to its feasibility tolerance (~1e-6), which is not an
        # overlap.  A real overlap is orders of magnitude larger.
        ev.append((round(a + half, 6), 1, obj))
        ev.append((round(b - half, 6), -1, obj))
    ev.sort(key=lambda x: (x[0], x[1]))
    cur = 0
    for (t, d, obj) in ev:
        cur += d
        if cur > cap:
            bad.append("%s overflow (%d > %d) at t=%.3f near %s"
                       % (label, cur, cap, t, obj))
            return


def check(inst, sched, tol=1e-6):
    P = inst.pieces()
    bad = []
    K = getattr(inst, "K", 1)

    def want(cond, msg):
        if not cond:
            bad.append(msg)

    # 1. assignment -------------------------------------------------------
    for p in P:
        want(p in sched["m"], "piece %s has no line" % (p,))

    # 2. pre-assembly -----------------------------------------------------
    for (i, h, j, g) in P:
        s = sched[(i, h, j, g)]
        mm = sched["m"][(i, h, j, g)]
        want(s["CS"] >= s["SS"] + inst.tS[i][j][mm] - tol,
             "CS < SS + tS for %s" % ((i, h, j, g),))

    # 3. line exclusivity --------------------------------------------------
    for mm in range(inst.m):
        iv = [(sched[p]["SS"], sched[p]["CS"], p) for p in P if sched["m"][p] == mm]
        _sweep(iv, 1, "line %d" % mm, bad)

    # 4. robot chain -------------------------------------------------------
    for (i, h, j, g) in P:
        s = sched[(i, h, j, g)]
        want(s["SL"] >= s["CS"] - tol, "SL < CS for %s" % ((i, h, j, g),))
        want(abs(s["CL"] - s["SL"] - inst.tL[i][j]) <= tol, "CL != SL+tL %s" % ((i, h, j, g),))
        want(s["SU"] >= s["CL"] - tol, "SU < CL for %s" % ((i, h, j, g),))
        want(abs(s["CU"] - s["SU"] - inst.tU[i][j]) <= tol, "CU != SU+tU %s" % ((i, h, j, g),))
        want(abs(s["CA"] - s["SA"] - inst.tA[i][j]) <= tol, "CA != SA+tA %s" % ((i, h, j, g),))

    # 5. robot exclusivity -------------------------------------------------
    ops = []
    for p in P:
        s = sched[p]
        ops.append((s["SL"], s["CL"], ("L",) + p))
        ops.append((s["SU"], s["CU"], ("U",) + p))
    _sweep(ops, 1, "robot", bad)

    # 6. loading station, capacity kappa, occupancy [C^U, S^A] --------------
    # The v2 document dropped the waiting-time bound of the previous draft
    # ("kappa >= 1 no longer sets an upper bound on the wait"), so it is not
    # checked here; only the capacity and the departure-after-arrival rule are.
    for (i, h, j, g) in P:
        s = sched[(i, h, j, g)]
        want(s["SA"] >= s["CU"] - tol, "SA < CU for %s" % ((i, h, j, g),))
    if inst.U == 0:
        for p_ in P:
            want(abs(sched[p_]["SA"] - sched[p_]["CU"]) <= tol,
                 "kappa=0: SA != CU for %s" % (p_,))
    else:
        iv = [(sched[p_]["CU"], sched[p_]["SA"], p_) for p_ in P]
        _sweep(iv, inst.U, "station", bad)

    # 7. AGV ---------------------------------------------------------------
    for veh in range(K):
        on = [p_ for p_ in P if sched["agv"].get(p_, 0) == veh]
        iv = [((sched[a]["SU"], sched[a]["CA"]) if inst.U == 0
               else (sched[a]["SA"], sched[a]["CA"]), a) for a in on]
        _sweep([(x[0][0], x[0][1], x[1]) for x in iv], 1, "AGV%d" % veh, bad)
    if inst.U == 0 and K == 1:
        # with rigid handover a retrieval may not start while the AGV is away:
        # no trip [SA_q, CA_q) may strictly contain SU_p
        iv = sorted((sched[q]["SA"], sched[q]["CA"]) for q in P)
        sa = [x[0] for x in iv]
        pref, m = [], -1e18
        for (a, b) in iv:
            m = max(m, b)
            pref.append(m)
        for p in P:
            u = sched[p]["SU"]
            k = bisect.bisect_left(sa, u - TOL)
            want(not (k > 0 and pref[k - 1] > u + TOL),
                 "U=0: AGV absent at retrieval start of %s" % (p,))

    # 8. kit completeness, precedence, assembly ----------------------------
    for (i, h, j) in inst.jobs():
        s = sched["SF"][(i, h, j)]
        for g in range(inst.d[i][j]):
            want(s >= sched[(i, h, j, g)]["CA"] - tol,
                 "kit not complete for %s" % ((i, h, j),))
        for jp in inst.Pre[j]:
            want(s >= sched["CF"][(i, h, jp)] - tol,
                 "precedence violated for %s" % ((i, h, j),))
        f = sched["f"][i]
        want(abs(sched["CF"][(i, h, j)] - s
                 - inst.d[i][j] * inst.tF[i][j][f]) <= tol,
             "CF != SF + d*tF for %s" % ((i, h, j),))

    # 9. final-assembly workstation exclusivity per (family, line) ---------
    for j in range(inst.k()):
        for f in range(inst.nf):
            iv = [(sched["SF"][jb], sched["CF"][jb], jb)
                  for jb in inst.jobs() if jb[2] == j and sched["f"][jb[0]] == f]
            _sweep(iv, 1, "FA j=%d f=%d" % (j, f), bad)

    # 10. shared buffer capacity, counted directly -------------------------
    iv = [(sched[p]["CS"], sched[p]["SL"], p) for p in P]
    _sweep(iv, inst.B, "buffer", bad)

    # 11. objective --------------------------------------------------------
    cmax = max(sched["CF"][jb] for jb in inst.jobs())
    want(abs(sched["Cmax"] - cmax) <= 1e-6 * max(1.0, cmax),
         "Cmax %.3f != max CF %.3f" % (sched["Cmax"], cmax))

    return bad
