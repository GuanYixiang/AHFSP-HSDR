# -*- coding: utf-8 -*-
"""AHFSP-HSDR: complete MILP, section 4 of the v2 model document.

Why this file exists
--------------------
``ahfsp.py`` stops at the kappa <= 1, K = 1 special case: it enforces pairwise
exclusion on the loading station (capacity one) and a single AGV for all
pieces.  The document, however, specifies

    (15)-(17)  station slots      z[a,lam], w[a,b]          for kappa >= 1
    (18)-(22)  AGV fleet          alpha[a,nu], sigma_a      for K >= 1

This module implements section 4 as written, for kappa in {0,1,2} and any
K >= 1, and it is deliberately solver-neutral:

    spec = build(inst)                  # variables, rows, objective
    solve_highs(spec, ...)              # local verification (highspy)
    solve_gurobi(spec, ...)             # exact runs on the server
    write_lp(spec, path)                # CPLEX LP, readable by gurobi_cl

Row names carry the equation number of the document, e.g. "16[a=3,b=5,lam=1]",
so any claim about the model can be traced back to a line of the paper.

Import policy: nothing here imports highspy or gurobipy at module level, so the
file can be shipped to a server that only has Gurobi.
"""
import json
import math

INF = float("inf")

# Bump whenever the model or a backend changes; run_milp.py prints it so that
# a stale copy on the server is obvious at a glance.
#   2026-11-28a  first complete implementation
#   2026-11-28b  integrality fix: p/q are general integers, not binaries
#   2026-11-29a  (LB) valid inequalities + MIP start + explicit status split
#   2026-11-29b  (29c)/(29d) accept a == b: the k-th arrival may be the piece
#                that is also the (k-B)-th departure, which the old model made
#                infeasible on capacity-feasible instances
VERSION = "2026-11-29b"


# --------------------------------------------------------------------- data
class Inst:
    """Minimal instance container (same shape as ahfsp.Inst, no solver import)."""

    def __init__(self, name, n, Q, d, tS, tL, tU, tA, tF, B, U, m, nf, Pre, K=1):
        self.name = name
        self.n = n
        self.Q = list(Q)
        self.d = d
        self.tS = tS
        self.tL = tL
        self.tU = tU
        self.tA = tA
        self.tF = tF
        self.B = B
        self.U = U
        self.m = m
        self.nf = nf
        self.Pre = Pre
        self.K = K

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
            H += (max(self.tS[i][j]) + self.tL[i][j] + self.tU[i][j]
                  + self.tA[i][j])
        for (i, h, j) in self.jobs():
            H += self.d[i][j] * max(self.tF[i][j])
        return H + 1.0


def inst_to_json(inst):
    return dict(name=inst.name, n=inst.n, Q=list(inst.Q), d=inst.d,
                tS=inst.tS, tL=inst.tL, tU=inst.tU, tA=inst.tA, tF=inst.tF,
                B=inst.B, kappa=inst.U, m=inst.m, nf=inst.nf,
                Pre=inst.Pre, K=inst.K)


def inst_from_json(o):
    return Inst(o["name"], o["n"], o["Q"], o["d"], o["tS"], o["tL"], o["tU"],
                o["tA"], o["tF"], o["B"], o["kappa"], o["m"], o["nf"],
                o["Pre"], K=o.get("K", 1))


# --------------------------------------------------------------------- spec
class Spec:
    """Solver-neutral model: variables, rows, objective."""

    def __init__(self, ub_default):
        self.ub_default = float(ub_default)
        self.names = []
        self.lb = []
        self.ub = []
        self.isint = []
        self.rows = []          # (coefs {idx: val}, lo, hi, name)
        self.obj = {}

    def var(self, name, lo=0.0, hi=None, integer=False):
        i = len(self.names)
        self.names.append(name)
        self.lb.append(float(lo))
        self.ub.append(self.ub_default if hi is None else float(hi))
        self.isint.append(1 if integer else 0)
        return i

    def row(self, coefs, lo=-INF, hi=INF, name=""):
        c = {k: float(v) for k, v in coefs.items() if v != 0.0}
        self.rows.append((c, float(lo), float(hi), name))

    def size(self):
        # NOTE: not every integer variable is binary.  The buffer position
        # variables p/q are general integers in 1..N; calling them "binaries"
        # (as this used to) both mis-reports the size and, if the solver is
        # told vtype=BINARY, cuts their domain down to {0,1} and makes the
        # model infeasible.
        nbin = sum(1 for i in range(len(self.names))
                   if self.isint[i] and self.ub[i] <= 1.0 + 1e-9)
        nint = sum(self.isint) - nbin
        return dict(vars=len(self.names), binaries=nbin, integers=nint,
                    rows=len(self.rows))


# ------------------------------------------------------------------- bounds
def lower_bounds(inst):
    """Valid lower bounds on Cmax: stage work plus a compulsory tail.

    Ported from gen2.lb_family, which was validated against all 1,560 DES runs
    (never above the best known schedule).  They are *valid inequalities*, not
    part of the model document: the disjunctive rows (6)-(29) are all relaxed by
    big-M in the LP, so without them the root relaxation sits several times below
    the trivial workload bound (measured: LP 66 vs bound 287 vs schedule 403 on
    S1-04/s2), and no optimality gap can be certified.
    """
    P = inst.pieces()
    k = inst.k()
    nf = inst.nf
    ws = sum(inst.tS[p[0]][p[2]][0] for p in P) / inst.m
    wr = sum(inst.tL[p[0]][p[2]] + inst.tU[p[0]][p[2]] for p in P)
    wa = sum(inst.tA[p[0]][p[2]] for p in P) / inst.K
    tf = [[min(inst.tF[i][j]) for j in range(inst.k())] for i in range(inst.n)]
    rem_after = {}
    for (i, h, j) in inst.jobs():
        rem_after[(i, h, j)] = sum(inst.d[i][jj] * tf[i][jj]
                                   for jj in range(j, inst.k()))
    tail = [inst.tL[p[0]][p[2]] + inst.tU[p[0]][p[2]] + inst.tA[p[0]][p[2]]
            + rem_after[(p[0], p[1], p[2])] for p in P]
    lb_s = ws + min(tail)
    lb_r = (min(inst.tS[p[0]][p[2]][0] for p in P) + wr
            + min(inst.tA[p[0]][p[2]] + rem_after[(p[0], p[1], p[2])] for p in P))
    lb_a = (min(inst.tS[p[0]][p[2]][0] + inst.tL[p[0]][p[2]] + inst.tU[p[0]][p[2]]
                for p in P) + wa + min(rem_after.values()))
    lb5 = 0.0
    for j in range(inst.k()):
        a0 = min(min(inst.tS[i][j]) + inst.tL[i][j] + inst.tU[i][j]
                 + inst.tA[i][j] for i in range(inst.n))
        on_j = sum(inst.d[i][j] * tf[i][j] for i in range(inst.n)) / nf
        after = min(sum(inst.d[i][jj] * tf[i][jj]
                        for jj in range(j + 1, inst.k()))
                    for i in range(inst.n))
        lb5 = max(lb5, a0 + on_j + after)
    return dict(lb_s=lb_s, lb_r=lb_r, lb_a=lb_a, lb5=lb5,
                lb=max(lb_s, lb_r, lb_a, lb5))


# --------------------------------------------------------------------- model
def build(inst, check_horizon=True, lb_rows=True):
    """Build section 4 of the document.  Returns (Spec, maps)."""
    H = inst.horizon()
    P = inst.pieces()
    N = len(P)
    a_of = {p: a for a, p in enumerate(P)}
    J = inst.k()
    m, nf, K, kap = inst.m, inst.nf, getattr(inst, "K", 1), inst.U
    Q = inst.Q
    sp = Spec(ub_default=H)

    # ---- variables (3.3, 3.4) -------------------------------------------
    x = {(a, mu): sp.var("x[%d,%d]" % (a, mu), 0, 1, True)
         for a in range(N) for mu in range(m)}
    yS, yA, w = {}, {}, {}
    for a in range(N):
        for b in range(a + 1, N):
            for mu in range(m):
                yS[(a, b, mu)] = sp.var("yS[%d,%d,%d]" % (a, b, mu), 0, 1, True)
            yA[(a, b)] = sp.var("yA[%d,%d]" % (a, b), 0, 1, True)
            if kap >= 1:
                w[(a, b)] = sp.var("w[%d,%d]" % (a, b), 0, 1, True)
    z = {}
    if kap >= 1:
        z = {(a, lam): sp.var("z[%d,%d]" % (a, lam), 0, 1, True)
             for a in range(N) for lam in range(kap)}
    alpha = {(a, nu): sp.var("alpha[%d,%d]" % (a, nu), 0, 1, True)
             for a in range(N) for nu in range(K)}

    yR = {}
    nt = 2 * N
    for u in range(nt):
        for v in range(u + 1, nt):
            yR[(u, v)] = sp.var("yR[%d,%d]" % (u, v), 0, 1, True)

    yF = {}
    for (i, h, j) in inst.jobs():
        for (i2, h2, j2) in inst.jobs():
            if j2 == j and (i, h) < (i2, h2):
                yF[(i, h, i2, h2, j)] = sp.var(
                    "yF[%d,%d,%d,%d,%d]" % (i, h, i2, h2, j), 0, 1, True)

    p = {a: sp.var("p[%d]" % a, 1, N, True) for a in range(N)}
    q = {a: sp.var("q[%d]" % a, 1, N, True) for a in range(N)}
    beta = {(a, b): sp.var("beta[%d,%d]" % (a, b), 0, 1, True)
            for a in range(N) for b in range(N) if a != b}
    delta = {(a, b): sp.var("delta[%d,%d]" % (a, b), 0, 1, True)
             for a in range(N) for b in range(N) if a != b}
    e = {(a, b): sp.var("e[%d,%d]" % (a, b), 0, 1, True)
         for a in range(N) for b in range(N)}
    # NOTE a == b is included on purpose: when the k-th arrival and the
    # (k-B)-th departure are the same piece (it is stored the moment it
    # arrives), the capacity row for that k is implied by (8) and the pair must
    # not be counted in (29d) -- see the comment there.

    r = {(i, f): sp.var("r[%d,%d]" % (i, f), 0, 1, True)
         for i in range(inst.n) for f in range(nf)}

    SS = {a: sp.var("SS[%d]" % a) for a in range(N)}
    CS = {a: sp.var("CS[%d]" % a) for a in range(N)}
    SL = {a: sp.var("SL[%d]" % a) for a in range(N)}
    CL = {a: sp.var("CL[%d]" % a) for a in range(N)}
    SU = {a: sp.var("SU[%d]" % a) for a in range(N)}
    CU = {a: sp.var("CU[%d]" % a) for a in range(N)}
    SA = {a: sp.var("SA[%d]" % a) for a in range(N)}
    CA = {a: sp.var("CA[%d]" % a) for a in range(N)}
    SF = {jb: sp.var("SF[%d,%d,%d]" % jb) for jb in inst.jobs()}
    CF = {jb: sp.var("CF[%d,%d,%d]" % jb) for jb in inst.jobs()}
    Ch = {(i, h): sp.var("Ch[%d,%d]" % (i, h))
          for i in range(inst.n) for h in range(Q[i])}
    Ci = {i: sp.var("Ci[%d]" % i) for i in range(inst.n)}
    Cmax = sp.var("Cmax")
    sp.obj[Cmax] = 1.0

    # ---- (LB) valid inequalities on Cmax --------------------------------
    lbs = lower_bounds(inst) if lb_rows else {}
    for _nm in ("lb_s", "lb_r", "lb_a", "lb5"):
        if _nm in lbs and lbs[_nm] > 0:
            sp.row({Cmax: 1.0}, lbs[_nm], INF, "(LB) %s" % _nm)

    # ---- (1)-(3) objective ----------------------------------------------
    for i in range(inst.n):
        sp.row({Cmax: 1.0, Ci[i]: -1.0}, 0, INF, "(2) cmax_ge_C[%d]" % i)
        for h in range(Q[i]):
            sp.row({Ci[i]: 1.0, Ch[(i, h)]: -1.0}, 0, INF, "(2) C[%d]>=Ch" % i)
            for j in range(J):
                sp.row({Ch[(i, h)]: 1.0, CF[(i, h, j)]: -1.0}, 0, INF,
                       "(3) Ch>=CF[%d,%d,%d]" % (i, h, j))

    # ---- (4) assignment --------------------------------------------------
    for a in range(N):
        sp.row({x[(a, mu)]: 1.0 for mu in range(m)}, 1.0, 1.0,
               "(4) one_line[%d]" % a)

    # ---- (5) pre-assembly completion ------------------------------------
    for a, (i, h, j, g) in enumerate(P):
        t = {CS[a]: 1.0, SS[a]: -1.0}
        for mu in range(m):
            t[x[(a, mu)]] = -inst.tS[i][j][mu]
        sp.row(t, 0, INF, "(5) CS>=SS+tS[%d]" % a)

    # ---- (6)(7) line mutual exclusion -----------------------------------
    for a in range(N):
        for b in range(a + 1, N):
            for mu in range(m):
                y = yS[(a, b, mu)]
                sp.row({SS[b]: 1.0, CS[a]: -1.0, y: -H,
                        x[(a, mu)]: -H, x[(b, mu)]: -H}, -3 * H, INF,
                       "(6) [%d,%d,line%d]" % (a, b, mu))
                sp.row({SS[a]: 1.0, CS[b]: -1.0, y: H,
                        x[(a, mu)]: -H, x[(b, mu)]: -H}, -2 * H, INF,
                       "(7) [%d,%d,line%d]" % (a, b, mu))

    # ---- (8)(9) robot chain ---------------------------------------------
    for a, (i, h, j, g) in enumerate(P):
        sp.row({SL[a]: 1.0, CS[a]: -1.0}, 0, INF, "(8) SL>=CS[%d]" % a)
        sp.row({CL[a]: 1.0, SL[a]: -1.0}, inst.tL[i][j], inst.tL[i][j],
               "(8) CL=SL+tL[%d]" % a)
        sp.row({SU[a]: 1.0, CL[a]: -1.0}, 0, INF, "(9) SU>=CL[%d]" % a)
        sp.row({CU[a]: 1.0, SU[a]: -1.0}, inst.tU[i][j], inst.tU[i][j],
               "(9) CU=SU+tU[%d]" % a)

    # ---- (10)(11) robot mutual exclusion --------------------------------
    for u in range(nt):
        for v in range(u + 1, nt):
            Su = SL[u // 2] if u % 2 == 0 else SU[u // 2]
            Cu = CL[u // 2] if u % 2 == 0 else CU[u // 2]
            Sv = SL[v // 2] if v % 2 == 0 else SU[v // 2]
            Cv = CL[v // 2] if v % 2 == 0 else CU[v // 2]
            y = yR[(u, v)]
            sp.row({Sv: 1.0, Cu: -1.0, y: -H}, -H, INF, "(10) [%d,%d]" % (u, v))
            sp.row({Su: 1.0, Cv: -1.0, y: H}, 0, INF, "(11) [%d,%d]" % (u, v))

    # ---- (12) departure after arrival -----------------------------------
    for a, (i, h, j, g) in enumerate(P):
        sp.row({SA[a]: 1.0, CU[a]: -1.0}, 0, INF, "(12) SA>=CU[%d]" % a)
        sp.row({CA[a]: 1.0, SA[a]: -1.0}, inst.tA[i][j], inst.tA[i][j],
               "(19) CA=SA+tA[%d]" % a)

    # ---- (13)(14) kappa = 0: rigid handover -----------------------------
    if kap == 0:
        for a in range(N):
            sp.row({SA[a]: 1.0, CU[a]: -1.0}, 0.0, 0.0, "(13) SA=CU[%d]" % a)
        for a in range(N):
            for b in range(N):
                if a == b:
                    continue
                for nu in range(K):
                    # SU_a >= CA_b - H(1 - yA[b,a]) - H(2 - al_a - al_b)
                    #   -> SU_a - CA_b - H*yA[b,a] - H*al_a - H*al_b >= -3H
                    base = {SU[a]: 1.0, CA[b]: -1.0,
                            alpha[(a, nu)]: -H, alpha[(b, nu)]: -H}
                    if b < a:                      # yA[b,a] is the variable
                        base[yA[(b, a)]] = -H
                        rhs = -3 * H
                    else:                          # yA[b,a] = 1 - yA[a,b]
                        base[yA[(a, b)]] = H
                        rhs = -2 * H
                    sp.row(base, rhs, INF, "(14) [%d,%d,nu%d]" % (a, b, nu))

    # ---- (15)(16)(17) kappa >= 1: station slots -------------------------
    if kap >= 1:
        for a in range(N):
            sp.row({z[(a, lam)]: 1.0 for lam in range(kap)}, 1.0, 1.0,
                   "(15) one_slot[%d]" % a)
        for a in range(N):
            for b in range(a + 1, N):
                y = w[(a, b)]
                for lam in range(kap):
                    # (16) SA_a <= CU_b + H(3 - z_a - z_b - w)
                    #   -> SA_a - CU_b + H z_a + H z_b + H w <= 3H
                    sp.row({SA[a]: 1.0, CU[b]: -1.0, y: H,
                            z[(a, lam)]: H, z[(b, lam)]: H},
                           -INF, 3 * H,
                           "(16) [%d,%d,lam%d]" % (a, b, lam))
                    # (17) SA_b <= CU_a + H(2 + w - z_a - z_b)
                    #   -> SA_b - CU_a - H w + H z_a + H z_b <= 2H
                    sp.row({SA[b]: 1.0, CU[a]: -1.0, y: -H,
                            z[(a, lam)]: H, z[(b, lam)]: H},
                           -INF, 2 * H,
                           "(17) [%d,%d,lam%d]" % (a, b, lam))

    # ---- (18) one vehicle per piece -------------------------------------
    for a in range(N):
        sp.row({alpha[(a, nu)]: 1.0 for nu in range(K)}, 1.0, 1.0,
               "(18) one_agv[%d]" % a)

    # ---- (20)(21) AGV mutual exclusion, per vehicle ---------------------
    for a in range(N):
        for b in range(a + 1, N):
            y = yA[(a, b)]
            for nu in range(K):
                if kap == 0:
                    # sigma = SU
                    sp.row({SU[b]: 1.0, CA[a]: -1.0, y: -H,
                            alpha[(a, nu)]: -H, alpha[(b, nu)]: -H},
                           -3 * H, INF, "(20) [%d,%d,nu%d]" % (a, b, nu))
                    sp.row({SU[a]: 1.0, CA[b]: -1.0, y: H,
                            alpha[(a, nu)]: -H, alpha[(b, nu)]: -H},
                           -2 * H, INF, "(21) [%d,%d,nu%d]" % (a, b, nu))
                else:
                    sp.row({SA[b]: 1.0, CA[a]: -1.0, y: -H,
                            alpha[(a, nu)]: -H, alpha[(b, nu)]: -H},
                           -3 * H, INF, "(20) [%d,%d,nu%d]" % (a, b, nu))
                    sp.row({SA[a]: 1.0, CA[b]: -1.0, y: H,
                            alpha[(a, nu)]: -H, alpha[(b, nu)]: -H},
                           -2 * H, INF, "(21) [%d,%d,nu%d]" % (a, b, nu))

    # ---- (22) symmetry breaking between vehicles ------------------------
    for a in range(N):
        for nu in range(K - 1):
            coef = {alpha[(a, nu + 1)]: 1.0}
            for a2 in range(a):
                coef[alpha[(a2, nu)]] = -1.0
            sp.row(coef, -INF, 0.0, "(22) [%d,nu%d]" % (a, nu))

    # ---- (23)(24)(25)(26) kit, precedence, assembly ---------------------
    for (i, h, j) in inst.jobs():
        for g in range(inst.d[i][j]):
            a = a_of[(i, h, j, g)]
            sp.row({SF[(i, h, j)]: 1.0, CA[a]: -1.0}, 0, INF,
                   "(23) kit[%d,%d,%d]" % (i, h, j))
        for jp in inst.Pre[j]:
            sp.row({SF[(i, h, j)]: 1.0, CF[(i, h, jp)]: -1.0}, 0, INF,
                   "(24) prec[%d,%d,%d]" % (i, h, j))
        t = {CF[(i, h, j)]: 1.0, SF[(i, h, j)]: -1.0}
        for f in range(nf):
            t[r[(i, f)]] = -inst.d[i][j] * inst.tF[i][j][f]
        sp.row(t, 0.0, 0.0, "(25) CF=SF+d*tF[%d,%d,%d]" % (i, h, j))
    for i in range(inst.n):
        sp.row({r[(i, f)]: 1.0 for f in range(nf)}, 1.0, 1.0,
               "(26) one_FA_line[%d]" % i)

    # ---- (27)(28) FA workstation exclusion per (family, line) -----------
    for (i, h, j) in inst.jobs():
        for (i2, h2, j2) in inst.jobs():
            if not (j2 == j and (i, h) < (i2, h2)):
                continue
            y = yF[(i, h, i2, h2, j)]
            for f in range(nf):
                sp.row({SF[(i2, h2, j)]: 1.0, CF[(i, h, j)]: -1.0, y: -H,
                        r[(i, f)]: -H, r[(i2, f)]: -H}, -3 * H, INF,
                       "(27) [%d,%d,j%d,f%d]" % (i, i2, j, f))
                sp.row({SF[(i, h, j)]: 1.0, CF[(i2, h2, j)]: -1.0, y: H,
                        r[(i, f)]: -H, r[(i2, f)]: -H}, -2 * H, INF,
                       "(28) [%d,%d,j%d,f%d]" % (i, i2, j, f))

    # ---- (29a) entry order ----------------------------------------------
    for a in range(N):
        for b in range(a + 1, N):
            y = beta[(a, b)]
            sp.row({p[b]: 1.0, p[a]: -1.0, y: -H}, 1 - H, INF,
                   "(29a) p[%d,%d]" % (a, b))
            sp.row({p[a]: 1.0, p[b]: -1.0, y: H}, 1.0, INF,
                   "(29a) p[%d,%d]" % (b, a))
            sp.row({CS[b]: 1.0, CS[a]: -1.0, y: -H}, -H, INF,
                   "(29a) CS[%d,%d]" % (a, b))

    # ---- (29b) exit order ------------------------------------------------
    for a in range(N):
        for b in range(a + 1, N):
            y = delta[(a, b)]
            sp.row({q[b]: 1.0, q[a]: -1.0, y: -H}, 1 - H, INF,
                   "(29b) q[%d,%d]" % (a, b))
            sp.row({q[a]: 1.0, q[b]: -1.0, y: H}, 1.0, INF,
                   "(29b) q[%d,%d]" % (b, a))
            sp.row({SL[b]: 1.0, SL[a]: -1.0, y: -H}, -H, INF,
                   "(29b) SL[%d,%d]" % (a, b))

    # ---- (29c)(29d) capacity: k-th arrival vs (k-B)-th departure ---------
    #
    # 2026-11-29b: a == b is a legal pair.  If the k-th arrival and the
    # (k-B)-th departure are the *same* piece, the capacity row reads
    # CS[a] >= SL[a], which (8) already enforces, so the pair carries no
    # information -- but the old a != b loop could not represent it and (29d)
    # still demanded exactly N-B ones.  An instance whose DES schedule is
    # capacity-feasible (max occupancy = B, verified on the timestamps) was
    # therefore INFEASIBLE: 3 of 16 sampled instances, e.g. S1-13/s8 (N=140,
    # B=4, piece 77 with CS = SL = 118, p-q = 4, sum(e) = 135 < 136).
    Beff = min(inst.B, N)
    for a in range(N):
        for b in range(N):
            y = e[(a, b)]
            sp.row({p[a]: -1.0, q[b]: 1.0, y: -H}, -Beff - H, INF,
                   "(29c) lo[%d,%d]" % (a, b))
            sp.row({p[a]: 1.0, q[b]: -1.0, y: -H}, Beff - H, INF,
                   "(29c) hi[%d,%d]" % (a, b))
            sp.row({CS[a]: 1.0, SL[b]: -1.0, y: -H}, -H, INF,
                   "(29c) time[%d,%d]" % (a, b))
    sp.row({e[(a, b)]: 1.0 for a in range(N) for b in range(N)},
           N - Beff, N - Beff, "(29d)")

    # ---- (30) symmetry breaking inside a family -------------------------
    # The pieces (i,h,j,0..d-1) are identical, so their labels can be permuted
    # freely.  Ordering them by SS is therefore WLOG: sort the d identical
    # pieces by start time and the constraint holds.
    #
    # The 2026-11-28 version also required CS[a1] <= CS[a2].  That is NOT WLOG:
    # two identical pieces can start in one order and enter the buffer in the
    # other (one of them is blocked on its line), and then no permutation of the
    # labels makes both orders hold.  The extra row cut off feasible schedules
    # and made the model infeasible on instances with blocking -- measured on
    # S3-13/s0 (N=35, kappa=1): the model was infeasible, dropping this single
    # row made it feasible again with Cmax equal to the DES value.
    for (i, h, j) in inst.jobs():
        for g in range(inst.d[i][j] - 1):
            a1 = a_of[(i, h, j, g)]
            a2 = a_of[(i, h, j, g + 1)]
            sp.row({SS[a1]: 1.0, SS[a2]: -1.0}, -INF, 0.0, "(30) SS[%d]" % a1)

    maps = dict(P=P, a_of=a_of, x=x, yS=yS, yR=yR, yA=yA, yF=yF, w=w, z=z,
                 alpha=alpha, p=p, q=q, beta=beta, delta=delta, e=e, r=r,
                 SS=SS, CS=CS, SL=SL, CL=CL, SU=SU, CU=CU, SA=SA, CA=CA,
                 SF=SF, CF=CF, Ch=Ch, Ci=Ci, Cmax=Cmax, H=H, lb=lbs)
    return sp, maps


# --------------------------------------------------------------------- solve
def solve_highs(sp, time_limit=120.0, gap=0.0, msg=False):
    import numpy as np
    import highspy

    nv = len(sp.names)
    indptr, indices, values = [0], [], []
    lo, hi = [], []
    for coefs, l, h, nm in sp.rows:
        for k, v in coefs.items():
            indices.append(k)
            values.append(v)
        indptr.append(len(indices))
        lo.append(l)
        hi.append(h)

    h = highspy.Highs()
    h.setOptionValue("output_flag", bool(msg))
    h.setOptionValue("log_to_console", bool(msg))
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("mip_rel_gap", float(gap))
    h.setOptionValue("mip_abs_gap", 0.0)
    h.addVars(nv, np.array(sp.lb), np.array(sp.ub))
    sel = np.where(np.array(sp.isint) > 0)[0].astype(np.int32)
    if len(sel):
        h.changeColsIntegrality(len(sel), sel,
                                np.array([highspy.HighsVarType.kInteger] * len(sel)))
    h.addRows(len(sp.rows), np.array(lo), np.array(hi), len(indices),
              np.array(indptr, dtype=np.int32),
              np.array(indices, dtype=np.int32),
              np.array(values))
    cost = np.zeros(nv)
    for k, v in sp.obj.items():
        cost[k] = v
    h.changeColsCost(nv, np.arange(nv, dtype=np.int32), cost)
    h.changeObjectiveSense(highspy.ObjSense.kMinimize)
    import time as _time
    _t0 = _time.perf_counter()
    h.run()
    _wall = _time.perf_counter() - _t0
    st = h.getModelStatus()
    info = h.getInfo()
    # A time limit can be hit *without* any feasible solution; in that case
    # getSolution() still returns the last (meaningless) iterate, and turning
    # it into a schedule produced hundreds of verifier violations.
    has_sol = getattr(info, "primal_solution_status", 0) == 2
    ok = has_sol and st in (highspy.HighsModelStatus.kOptimal,
                            highspy.HighsModelStatus.kTimeLimit,
                            highspy.HighsModelStatus.kSolutionLimit)
    x = list(h.getSolution().col_value) if ok else None
    bound = None
    for attr in ("mip_dual_bound", "objective_function_value"):
        if not hasattr(info, attr):
            continue
        v = float(getattr(info, attr))
        # keep the dual bound even when no feasible solution was found: for a
        # time-limited run it is the only usable certificate
        if -1e30 < v < 1e30:
            bound = v
            break
    return dict(status=str(st).split(".")[-1], x=x,
                obj=float(h.getObjectiveValue()) if x else None,
                bound=bound, runtime=_wall,
                nodes=int(info.mip_node_count) if hasattr(info, "mip_node_count") else None)


def solve_gurobi(sp, time_limit=600.0, gap=1e-6, msg=False, threads=0,
                 start=None, fix=None, phase1_limit=30.0, logfile="",
                 params=None):
    """Solve with Gurobi.

    start : optional starting vector (MIPStart), length len(sp.names).
    fix   : optional {variable index: value}.  A short phase-1 solve is run with
            those variables fixed (the DES schedule: timestamps + buffer ranks),
            which finds a complete feasible vector; its value becomes the MIP
            start, the bounds are then restored and the real solve begins.  The
            phase-1 point is only a starting point -- it never restricts the
            model that phase 2 explores.
    params: optional dict of extra Gurobi parameters, e.g. {"Symmetry": 2}.

    Status is reported explicitly instead of collapsing everything into
    "INFEASIBLE_OR_NO_SOL": INFEASIBLE / INF_OR_UNBD / UNBOUNDED when Gurobi
    proves it, TIME_LIMIT_NO_SOL when the limit is hit without any incumbent,
    OPTIMAL / TIME_LIMIT / SUBOPTIMAL otherwise.
    """
    import time as _time
    import gurobipy as gp
    from gurobipy import GRB

    nv = len(sp.names)
    m = gp.Model("ahfsp")
    m.Params.OutputFlag = 1 if msg else 0
    m.Params.TimeLimit = float(time_limit)
    m.Params.MIPGap = float(gap)
    if threads:
        m.Params.Threads = int(threads)
    if logfile:
        m.Params.LogFile = str(logfile)
    for k_, v_ in (params or {}).items():
        try:
            setattr(m.Params, k_, v_)
        except Exception:                          # noqa: BLE001
            pass
    # An integer variable with ub > 1 must stay a general integer.  Declaring
    # it BINARY would restrict its domain to {0,1} and, for the buffer
    # position variables p/q (bounds 1..N), make every instance infeasible.
    vtype = []
    for i in range(nv):
        if not sp.isint[i]:
            vtype.append(GRB.CONTINUOUS)
        elif sp.ub[i] <= 1.0 + 1e-9:
            vtype.append(GRB.BINARY)
        else:
            vtype.append(GRB.INTEGER)
    x = m.addVars(nv, lb=sp.lb, ub=sp.ub, vtype=vtype, name="v")
    for i in range(nv):
        x[i].VarName = sp.names[i]
    for coefs, lo, hi, nm in sp.rows:
        expr = gp.quicksum(c * x[k] for k, c in coefs.items())
        if lo == hi:
            m.addConstr(expr == lo, name=nm)
        elif hi == INF:
            m.addConstr(expr >= lo, name=nm)
        elif lo == -INF:
            m.addConstr(expr <= hi, name=nm)
        else:
            m.addConstr(expr >= lo, name=nm)
            m.addConstr(expr <= hi, name=nm + "_u")
    m.setObjective(gp.quicksum(c * x[k] for k, c in sp.obj.items()), GRB.MINIMIZE)

    info = dict(warm=0, phase1="skip", phase1_obj=None, phase1_sec=0.0)
    vlist = None

    # ---------------------------------------------------------- phase 1
    if fix:
        vlist = [x[i] for i in range(nv)]
        idx = list(fix)
        vals = [float(fix[i]) for i in idx]
        try:
            m.setAttr("LB", [vlist[i] for i in idx], vals)
            m.setAttr("UB", [vlist[i] for i in idx], vals)
            m.Params.TimeLimit = float(phase1_limit)
            t1 = _time.time()
            m.optimize()
            info["phase1_sec"] = _time.time() - t1
            if m.SolCount > 0:
                start = m.getAttr("X", vlist)
                info["warm"] = 1
                info["phase1"] = "FOUND"
                info["phase1_obj"] = float(m.ObjVal)
            else:
                info["phase1"] = "NO_SOL_%d" % m.Status
            m.setAttr("LB", [vlist[i] for i in idx], [sp.lb[i] for i in idx])
            m.setAttr("UB", [vlist[i] for i in idx], [sp.ub[i] for i in idx])
        except Exception as e:                     # noqa: BLE001
            info["phase1"] = "ERROR_%s" % type(e).__name__
        m.Params.TimeLimit = float(time_limit)

    # ---------------------------------------------------------- phase 2
    if start is not None:
        try:
            if vlist is None:
                vlist = [x[i] for i in range(nv)]
            m.setAttr("Start", vlist, [float(v) for v in start])
        except Exception:                          # noqa: BLE001
            info["warm"] = 0
    m.optimize()

    st = m.Status
    bound = float(m.ObjBound) if m.ObjBound < 1e99 else None
    if m.SolCount == 0:
        name = {GRB.INFEASIBLE: "INFEASIBLE",
                GRB.INF_OR_UNBD: "INF_OR_UNBD",
                GRB.UNBOUNDED: "UNBOUNDED",
                GRB.TIME_LIMIT: "TIME_LIMIT_NO_SOL",
                GRB.INTERRUPTED: "INTERRUPTED_NO_SOL",
                GRB.NODE_LIMIT: "NODE_LIMIT_NO_SOL"}.get(st, "NO_SOL_%d" % st)
        return dict(status=name, x=None, obj=None, bound=bound,
                    runtime=m.Runtime, nodes=int(m.NodeCount), **info)
    sol = m.getAttr("X", [x[i] for i in range(nv)])
    if st == GRB.OPTIMAL:
        status = "OPTIMAL"
    elif st in (GRB.TIME_LIMIT, GRB.INTERRUPTED, GRB.NODE_LIMIT):
        status = "TIME_LIMIT"
    else:
        status = "SUBOPTIMAL_%d" % st
    return dict(status=status, x=sol, obj=float(m.ObjVal), bound=bound,
                runtime=m.Runtime, nodes=int(m.NodeCount), **info)


def write_lp(sp, path):
    """CPLEX LP format; gurobi_cl reads it directly.

    Variable names are sanitised ( [ ] , ( ) -> _ ) because LP readers differ
    in which punctuation they allow; the mapping is one to one and the
    original name is recoverable by the same rule.
    """
    def num(v):
        return ("%.12g" % v)

    def clean(nm):
        for ch in "[](),":
            nm = nm.replace(ch, "_")
        return nm

    names = [clean(n) for n in sp.names]
    with open(path, "w", encoding="utf-8") as f:
        f.write("Minimize\n obj:")
        for k, c in sp.obj.items():
            f.write(" %s %s" % (num(c), names[k]))
        f.write("\nSubject To\n")
        nrow = 0
        for coefs, lo, hi, nm in sp.rows:
            terms = " ".join("%s %s" % (num(c), names[k])
                             for k, c in coefs.items())
            tag = " c%d" % nrow
            if lo == hi:
                f.write("%s: %s = %s\n" % (tag, terms, num(lo)))
            elif hi == INF:
                f.write("%s: %s >= %s\n" % (tag, terms, num(lo)))
            elif lo == -INF:
                f.write("%s: %s <= %s\n" % (tag, terms, num(hi)))
            else:
                f.write("%s: %s >= %s\n" % (tag, terms, num(lo)))
                f.write(" u%d: %s <= %s\n" % (nrow, terms, num(hi)))
            nrow += 1
        f.write("Bounds\n")
        for i in range(len(names)):
            f.write(" %s <= %s <= %s\n" % (num(sp.lb[i]), names[i],
                                           num(sp.ub[i])))
        bins = [names[i] for i in range(len(names))
                if sp.isint[i] and sp.ub[i] <= 1.0 + 1e-9]
        gens = [names[i] for i in range(len(names))
                if sp.isint[i] and sp.ub[i] > 1.0 + 1e-9]
        if bins:
            f.write("Binaries\n")
            for nm in bins:
                f.write(" %s\n" % nm)
        if gens:
            # p/q are general integers 1..N; putting them under "Binaries"
            # (as this used to) is at best reader-dependent, at worst wrong.
            f.write("Generals\n")
            for nm in gens:
                f.write(" %s\n" % nm)
        f.write("End\n")


# --------------------------------------------------------------------- output
def schedule_from_solution(sp, maps, xs, inst):
    """Convert a solution vector into the schedule dict used by verify.py."""
    P, a_of = maps["P"], maps["a_of"]
    out = {"Cmax": float(xs[maps["Cmax"]]), "m": {}, "f": {}, "SF": {}, "CF": {}}
    for a, p_ in enumerate(P):
        out[p_] = {k: float(xs[maps[k][a]]) for k in
                   ("SS", "CS", "SL", "CL", "SU", "CU", "SA", "CA")}
        mus = [mu for mu in range(inst.m) if xs[maps["x"][(a, mu)]] > 0.5]
        out["m"][p_] = mus[0] if mus else 0
    for i in range(inst.n):
        fs = [f for f in range(inst.nf) if xs[maps["r"][(i, f)]] > 0.5]
        out["f"][i] = fs[0] if fs else 0
    for jb in inst.jobs():
        out["SF"][jb] = float(xs[maps["SF"][jb]])
        out["CF"][jb] = float(xs[maps["CF"][jb]])
    out["agv"] = {}
    for a, p_ in enumerate(P):
        nu = [n for n in range(getattr(inst, "K", 1))
              if xs[maps["alpha"][(a, n)]] > 0.5]
        out["agv"][p_] = nu[0] if nu else 0
    return out
