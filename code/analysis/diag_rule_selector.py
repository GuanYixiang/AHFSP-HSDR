# -*- coding: utf-8 -*-
"""Diagnostic: can a design-factor lookup recover any of the 6-rule oracle gain?

The "learn which rule to run" idea needs a predictable mapping from instance
features to the winning rule.  This script measures the cheapest such mapping:
a per-cell lookup table (which rule has the lowest training mean inside the
cell), evaluated by leave-one-design-block-out.

Result (2026-12-02): the table never beats the constant MWKR.  Oracle = 0.499 pp,
cell lookups = 0.000 to -0.186 pp, i.e. the design factors carry no usable
signal for rule selection.  Kept as evidence for the "why not learn it" note.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
m = pd.read_csv(os.path.join(ROOT, "data", "tables", "master_1560.csv"))
rules = ["MWKR", "SPT", "LPT", "FCFS", "DEADLINE", "RND"]
C = pd.DataFrame({r: m["gate_" + r] for r in rules})
mw = C["MWKR"].to_numpy()
oracle = C.min(axis=1).to_numpy()


def gain(pred):
    return float(((mw - pred) / mw * 100).mean())


print("constant MWKR      : %.3f pp" % gain(mw))
print("oracle (best of 6) : %.3f pp" % gain(oracle))


def cv(cellcols, minn=8):
    chosen = np.zeros(len(m))
    for b in m["design"].unique():
        te = (m["design"] == b).to_numpy()
        tr = ~te
        key_tr = m.loc[tr, cellcols].astype(str).agg("|".join, axis=1)
        best_tr = C.loc[tr].groupby(key_tr).mean()
        cnt = C.loc[tr].groupby(key_tr).size()
        key_te = m.loc[te, cellcols].astype(str).agg("|".join, axis=1)
        for idx, k in zip(np.where(te)[0], key_te):
            if k in best_tr.index and cnt[k] >= minn:
                r = best_tr.loc[k].idxmin()
            else:
                r = "MWKR"
            chosen[idx] = C.iloc[idx][r]
    return gain(chosen)


for cols in (["m"], ["K"], ["kappa"], ["m", "K"], ["m", "K", "kappa"],
             ["K", "kappa"], ["m", "kappa"]):
    print("cell lookup %-22s: %.3f pp" % ("(" + ",".join(cols) + ")", cv(cols)))
