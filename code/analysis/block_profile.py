# -*- coding: utf-8 -*-
"""Per-block factor profile: what actually moves in each design block.

Reads master_1560.csv (one row per instance) and 设计点清单.csv (one row per
design point, for dist / mix which the master table does not carry), prints
the observed level set of every factor per block, and writes
tables/T20_blocks_profile.md.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BASE = os.path.join(ROOT, "data")
m = pd.read_csv(os.path.join(BASE, "tables", "master_1560.csv"))

dp = pd.read_csv(os.path.join(BASE, "design_points.csv"),
                 encoding="utf-8-sig")
dp.columns = ["block", "point", "n", "k", "m", "K", "kappa", "br", "nf", "dist",
              "mix", "tL", "tU", "rho", "group", "alpha"]
m = m.merge(dp[["point", "dist", "mix", "br"]], on="point", how="left")
assert m["dist"].notna().all(), "unmatched points"

ORDER = ["S1", "S2", "S3", "S3K", "T1", "T2", "T3", "T4", "T4b"]
NUM = ["n", "k", "m", "K", "kappa", "B", "nf"]


def fmt_num(vals):
    v = sorted(set(float(x) for x in vals))
    if len(v) == 1:
        return "%g" % v[0]
    if len(v) <= 6:
        return "/".join("%g" % x for x in v)
    return "%g\u2013%g" % (v[0], v[-1])


def fmt_str(vals):
    v = sorted({str(x) for x in vals})
    return "/".join(v)


rows = []
for b in ORDER:
    s = m[m["design"] == b]
    r = dict(block=b, points=s["point"].nunique(), instances=len(s))
    for f in NUM:
        r[f] = fmt_num(s[f].tolist())
    r["dist"] = fmt_str(s["dist"].tolist())
    r["mix"] = fmt_str(s["mix"].tolist())
    r["N_range"] = "%d\u2013%d" % (s["N"].min(), s["N"].max())
    rows.append(r)

cols = ["block", "points", "instances", "n", "k", "m", "K", "kappa", "B", "nf",
        "dist", "mix", "N_range"]
hdr_cn = {"block": "块", "points": "点数", "instances": "实例", "kappa": "\u03ba",
          "nf": "n_f", "N_range": "N"}
hdr = [hdr_cn.get(c, c) for c in cols]
print("%-5s %5s %6s  %-8s %-8s %-8s %-5s %-5s %-11s %-5s %-7s %-5s %s"
      % tuple(hdr))
for r in rows:
    print("%-5s %5d %6d  %-8s %-8s %-8s %-5s %-5s %-11s %-5s %-7s %-5s %s"
          % tuple(r[c] for c in cols))
print("total %d instances, %d points" % (len(m), m["point"].nunique()))

out = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
for r in rows:
    out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
p = os.path.join(BASE, "tables", "T20_blocks_profile.md")
with open(p, "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
print("wrote", p)
