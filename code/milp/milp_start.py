# -*- coding: utf-8 -*-
"""DES-driven starting point for the MILP (phase-1 restriction).

Why
---
With the buffer-capacity block (29c) in place, neither Gurobi (300 s) nor HiGHS
(45-60 s, even with the objective set to 0) finds *any* feasible point on a
35-piece instance.  The block that does it is the rank-time coupling
``CS[a] >= SL[b]`` for the 23 rank-shift pairs: it ties 3N^2 free rank binaries
to the whole time chain, and the cold-start heuristics cannot enter.

The same model, however, accepts the DES schedule instantly once the timestamps
and the buffer ranks are fixed (measured: 0.1 s, verifier 0 violations,
Cmax equal to the DES value).  This module produces exactly that fixing:
{MILP variable index: value} for

  * the eight timestamps per piece and Cmax,
  * the buffer ranks p/q and the induced beta/delta/e.

`solve_gurobi(..., fix=...)` runs a short phase-1 solve with those variables
fixed, keeps the resulting complete vector as the MIP start, then restores the
bounds and solves the real model.  Phase 1 is a *restriction* of the feasible
set, so it can only produce an upper bound (an incumbent), never a better one;
it cannot make the reported optimum wrong.
"""
import milp_v2 as M
from des import Decoder


# ---------------------------------------------------------------- rules
class Policy:
    """Minimal stand-in for run_rollout3.Policy (seq / pick_ret / pick_store / gate)."""

    def __init__(self, name, seq, pick_ret, pick_store, gate):
        self.name = name
        self.seq = seq
        self.pick_ret = pick_ret
        self.pick_store = pick_store
        self.gate = gate


def gate_threshold(dec, st, rt):
    """The official rule: store once the shared buffer is half full."""
    return len(dec.buffer) >= 0.5 * dec.inst.B


def gate_never_store(dec, st, rt):
    """Retrieve-first: only store when no retrieval is possible."""
    return False


def _key_tau(dec, p):
    return -dec._tau()[p[2]]


def _pick_tau(dec, c):
    tau = dec._tau()
    return max(c, key=lambda p: (tau[p[2]], -p[0], -p[2], -p[3]))


def mwkr_policy(gate="thresh"):
    g = gate_never_store if gate == "retr" else gate_threshold
    return Policy("MWKR", _key_tau, _pick_tau, _pick_tau, g)


def des_run(inst, gate="thresh"):
    dec = Decoder(inst, pol=mwkr_policy(gate))
    return dec, dec.run()


# ------------------------------------------------------------- start point
def start_fix(inst, sp, maps, gate="thresh", with_times=True):
    """Return ({index: value}, des_cmax) for the phase-1 restriction."""
    dec, s = des_run(inst, gate=gate)
    idx = {nm: i for i, nm in enumerate(sp.names)}
    P = maps["P"]
    a_of = maps["a_of"]
    fix = {}

    # (30) requires SS to be non-decreasing in g.  The DES spreads the pieces of
    # one job over several lines (least-load), so its start times need not be in
    # g order; the pieces are identical, so relabelling them by SS is a pure
    # renaming and does not change the schedule.
    des_of = {}
    byjob = {}
    for q in P:
        byjob.setdefault((q[0], q[1], q[2]), []).append(q)
    for key, ms in byjob.items():
        ds = sorted(ms, key=lambda q: (dec.T[q]["SS"], q))
        for mp, dp in zip(sorted(ms), ds):
            des_of[mp] = dp

    if with_times:
        for p in P:
            a = a_of[p]
            T = dec.T[des_of[p]]
            for nm in ("SS", "CS", "SL", "CL", "SU", "CU", "SA", "CA"):
                fix[idx["%s[%d]" % (nm, a)]] = T[nm]
        fix[idx["Cmax"]] = s["Cmax"]

    B = min(inst.B, len(P))
    p_rank = {p: i + 1 for i, p in enumerate(
        sorted(P, key=lambda q: (dec.T[des_of[q]]["CS"], q)))}
    q_rank = {p: i + 1 for i, p in enumerate(
        sorted(P, key=lambda q: (dec.T[des_of[q]]["SL"], q)))}
    for a in range(len(P)):
        fix[idx["p[%d]" % a]] = p_rank[P[a]]
        fix[idx["q[%d]" % a]] = q_rank[P[a]]
    for a in range(len(P)):
        pa = p_rank[P[a]]
        for b in range(a + 1, len(P)):
            fix[idx["beta[%d,%d]" % (a, b)]] = 1 if pa < p_rank[P[b]] else 0
            fix[idx["delta[%d,%d]" % (a, b)]] = 1 if q_rank[P[a]] < q_rank[P[b]] else 0
    ne = 0
    for a in range(len(P)):
        pa = p_rank[P[a]]
        for b in range(len(P)):
            # b == a is allowed: it is the case "this piece is stored the
            # moment it arrives", where (29c) reduces to (8) and the pair still
            # has to be counted by (29d).
            v = 1 if pa - q_rank[P[b]] == B else 0
            ne += v
            fix[idx["e[%d,%d]" % (a, b)]] = v
    return fix, s["Cmax"], dict(des_cmax=s["Cmax"], e_pairs=ne,
                                n_fix=len(fix))
