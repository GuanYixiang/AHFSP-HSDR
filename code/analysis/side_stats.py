# -*- coding: utf-8 -*-
"""Small side statistics quoted in the report but not worth a table."""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
D1 = os.path.join(ROOT, "data")
D2 = os.path.join(ROOT, "data")
T = os.path.join(ROOT, "data", "tables")
pd.set_option("display.width", 220)
m = pd.read_csv(os.path.join(T, "master_1560.csv"))
g = m[m["obj"].notna()].copy()
TOL = 1e-3

print("== SA budget / effort")
for lab, ev, acc in (("SA (official)", "evals_sa", "acc_sa"), ("SA (retr)", "evals_sar", "acc_sar")):
    print("%-14s evals mean %.0f median %.0f sum %d | mean accept %.0f (%.0f%%)"
          % (lab, m[ev].mean(), m[ev].median(), m[ev].sum(), m[acc].mean(),
             100.0 * m[acc].mean() / m[ev].mean()))
print("OSRA evals: mean %.1f median %.0f max %d sum %d"
      % (m.evals.mean(), m.evals.median(), m.evals.max(), m.evals.sum()))

print("\n== MILP scale")
print("vars  ", g.vars.describe().round(0).to_dict() if "vars" in g else "n/a")
print("nodes median %.0f mean %.1f ; nodes==0/1: %d ; nodes<=10: %d"
      % (g.nodes.median(), g.nodes.mean(), (g.nodes <= 1).sum(), (g.nodes <= 10).sum()))
print("runtime median %.1f ; phase1 median %.2f max %.2f"
      % (g.runtime_r1.median(), g.phase1_sec_r1.median(), max(g.phase1_sec_r1.max(), g.phase1_sec_r2.max())))
tl = g[g.status == "TIME_LIMIT"]
print("TIME_LIMIT rows %d ; nodes<=1: %d (%.1f%%) ; never branched (>10 nodes): %d"
      % (len(tl), (tl.nodes <= 1).sum(), 100.0 * (tl.nodes <= 1).mean(), (tl.nodes > 10).sum()))
imp = (g.ref - g.obj) / g.ref * 100
print("MILP improvements over DES: n=%d mean %.2f%% median %.2f%% max %.2f%%"
      % ((g.obj < g.ref - TOL).sum(), imp[g.obj < g.ref - TOL].mean(),
         imp[g.obj < g.ref - TOL].median(), imp.max()))
print("gap_pct: median %.2f mean %.2f ; gap==0: %d"
      % (g.gap_pct.median(), g.gap_pct.mean(), (g.gap_pct <= 1e-9).sum()))
print("OPTIMAL blocks:", g[g.status == "OPTIMAL"].design.value_counts().to_dict())
non_t3 = g[(g.status == "OPTIMAL") & (g.design != "T3")]
print("non-T3 optima:", len(non_t3))
print(non_t3[["point", "seed", "ref", "obj", "lb", "N", "nodes"]].to_string(index=False))

print("\n== where the 205 MILP improvements sit")
d = g[g.obj < g.ref - TOL]
print(d.design.value_counts().to_dict())
print("N of improved rows: min %d median %.0f max %d" % (d.N.min(), d.N.median(), d.N.max()))

print("\n== V5 vs MILP detail")
print("V5 better %d, tie %d, MILP better %d"
      % ((g.obj > g.V5u + TOL).sum(), (np.abs(g.obj - g.V5u) <= TOL).sum(), (g.obj < g.V5u - TOL).sum()))
w = g[g.obj > g.V5u + TOL]
print("when V5 wins: mean %.2f%% median %.2f%%"
      % (((g.obj - g.V5u) / g.obj * 100)[g.obj > g.V5u + TOL].mean(),
         ((g.obj - g.V5u) / g.obj * 100)[g.obj > g.V5u + TOL].median()))

print("\n== SA+retr vs V5u on the 700 MILP rows")
print("SA+retr better %d, tie %d, worse %d"
      % ((g.cmax_sar < g.V5u - TOL).sum(), (np.abs(g.cmax_sar - g.V5u) <= TOL).sum(),
         (g.cmax_sar > g.V5u + TOL).sum()))

print("\n== best-of-all vs LB")
print("min(all,V5u,SA+retr,MILP) == lb: %d"
      % (np.abs(g[["V5u", "cmax_sar", "obj"]].min(axis=1) - g.lb) <= 1e-6).sum())

print("\n== dedup effect on the headline means")
for lab, col in (("V0", "V0"), ("OSRA", "cmax_osra"), ("SA", "cmax_sa"), ("MWKR+retr", "Rinf_u"),
                 ("V5", "V5u"), ("SA+retr", "cmax_sar")):
    a = ((m.ref - m[col]) / m.ref * 100).mean()
    b = ((m[m.keep].ref - m[m.keep][col]) / m[m.keep].ref * 100).mean()
    print("%-10s all %.3f  dedup %.3f  delta %+.3f" % (lab, a, b, b - a))

print("\n== rows with zero gain (V5u)")
z = np.abs(m.V5u - m.ref) <= 1e-9
print("V5u == ref on %d (%.1f%%); of these, m=1: %d, B=1: %d"
      % (z.sum(), 100 * z.mean(), (m[z].m == 1).sum(), (m[z].B == 1).sum()))

print("\n== block T3 degeneracy")
t3 = m[m.design == "T3"]
print("T3 rows %d, distinct hashes %d, V5u values %s" % (len(t3), t3.hash.nunique(), sorted(t3.V5u.unique())[:5]))
