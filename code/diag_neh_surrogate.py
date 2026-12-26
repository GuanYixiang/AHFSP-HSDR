# -*- coding: utf-8 -*-
"""Diagnostic: does the NEH surrogate rank orders the same way the DES does?

Compares three static order priorities on a handful of instances:
   MWKR order, LPT (the NEH seed order), NEH (insertion on the surrogate).
Prints, per instance: surrogate makespan and real DES Cmax (retrieve-first).
If the surrogate ranks NEH best but the DES ranks it worst, the appendix row is
evidence about the surrogate (it ignores the AGV stage), not about NEH per se.
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import neh_rule as nr                                        # noqa: E402
from des import Decoder                                      # noqa: E402
from run_rollout3 import Inst, Policy, gate_never_store      # noqa: E402

ROOT = os.path.dirname(HERE)
INST = os.path.join(ROOT, "data", "instances_all")


def order_rank(order):
    return {i: k for k, i in enumerate(order)}


def run(inst, rank, seed=0):
    pol = Policy("X", lambda d, p: (rank[p[0]], p[2], p[1], p[3]),
                 lambda d, c: min(c, key=lambda p: (rank[p[0]], p[2], p[1], p[3])),
                 lambda d, c: min(c, key=lambda p: (rank[p[0]], p[2], p[1], p[3])),
                 gate_never_store)
    key = {p: random.Random(seed * 100003 + i).random()
           for i, p in enumerate(inst.pieces())}
    return Decoder(inst, pol=pol, key=key).run()


def main(names):
    print("%-10s %-6s %10s %10s %10s   %10s %10s %10s"
          % ("point", "N", "sur_mwkr", "sur_lpt", "sur_neh",
             "des_mwkr", "des_lpt", "des_neh"))
    for fn in names:
        d = json.load(open(os.path.join(INST, fn + ".json"), encoding="utf-8"))
        inst = Inst(d)
        key = {p: random.Random(i).random() for i, p in enumerate(inst.pieces())}
        dec = Decoder(inst, pol=Policy("M", None, None, None, gate_never_store),
                      key=key)
        tau = dec._tau()
        piece_order = sorted(inst.pieces(), key=lambda p: (-tau[p[2]], p))
        seen, mw = set(), []
        for p in piece_order:
            if p[0] not in seen:
                seen.add(p[0])
                mw.append(p[0])
        work = [sum(inst.Q[i] * inst.d[i][j] * inst.tS[i][j][0]
                    for j in range(inst.k())) for i in range(inst.n)]
        lpt = sorted(range(inst.n), key=lambda i: -work[i])
        neh = nr.neh_order(inst)
        print("%-10s %-6d %10.1f %10.1f %10.1f   %10.1f %10.1f %10.1f"
              % (fn.split("__")[0], d["N"],
                 nr.surrogate_makespan(mw, inst),
                 nr.surrogate_makespan(lpt, inst),
                 nr.surrogate_makespan(neh, inst),
                 run(inst, order_rank(mw))["Cmax"],
                 run(inst, order_rank(lpt))["Cmax"],
                 run(inst, order_rank(neh))["Cmax"]))


if __name__ == "__main__":
    man = [l.strip() for l in open(os.path.join(INST, "manifest.csv"),
                                   encoding="utf-8-sig")][1:]
    picks = []
    for line in man:
        inst_file, point, seed = line.split(",")[:3]
        if seed == "0" and point in ("S1-00", "S1-05", "S2-00", "T1-u0-K1-r2.0",
                                     "S3-00", "S3K-05", "T4-a1.5-n20"):
            picks.append(inst_file)
    main(picks[:7])
