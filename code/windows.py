# -*- coding: utf-8 -*-
"""Stage 0 of the technical draft: time windows of the nominal network.

Nodes are activities with durations; edges are precedence relations (lag 0).
EST is propagated forward from the sources, LST backward from the sink
carrying the heuristic upper bound `ub`.

The network is a relaxation: pre-assembly uses the fastest eligible line,
assembly uses the fastest eligible FA line, and no resource is shared.
"""
from collections import defaultdict


def build(inst, ub):
    P = inst.pieces()
    jobs = inst.jobs()
    a_of = {p: a for a, p in enumerate(P)}

    act = []           # id -> (name, dur, preds)
    idx = {}

    def add(key, dur, preds):
        idx[key] = len(act)
        act.append((key, float(dur), [idx[p] for p in preds]))

    for a, (i, h, j, g) in enumerate(P):
        add((a, "SS"), min(inst.tS[i][j]), [])
        add((a, "SL"), 0.0, [(a, "SS")])
        add((a, "L"), inst.tL[i][j], [(a, "SL")])
        add((a, "SU"), inst.tU[i][j], [(a, "L")])
        add((a, "A"), inst.tA[i][j], [(a, "SU")])

    for (i, h, j) in jobs:
        preds = [((a_of[(i, h, j, g)]), "A") for g in range(inst.d[i][j])]
        for jp in inst.Pre[j]:
            preds.append(((i, h, jp), "F"))
        add(((i, h, j), "F"), inst.d[i][j] * min(inst.tF[i][j]), preds)

    # forward
    est = [0.0] * len(act)
    for k, (_, dur, preds) in enumerate(act):
        est[k] = max([est[p] + act[p][1] for p in preds] + [0.0])

    # backward
    succ = defaultdict(list)
    for k, (_, _, preds) in enumerate(act):
        for p in preds:
            succ[p].append(k)
    lst = [ub] * len(act)
    for k in range(len(act) - 1, -1, -1):
        if succ[k]:
            lst[k] = min(lst[s] for s in succ[k]) - act[k][1]
        else:
            lst[k] = ub

    lst_su = {}
    est_su = {}
    for a in range(len(P)):
        lst_su[P[a]] = lst[idx[(a, "SU")]]
        est_su[P[a]] = est[idx[(a, "SU")]]
    lst_f = {jb: lst[idx[(jb, "F")]] for jb in jobs}
    est_f = {jb: est[idx[(jb, "F")]] for jb in jobs}
    return dict(lst_su=lst_su, est_su=est_su, lst_f=lst_f, est_f=est_f, ub=ub)
