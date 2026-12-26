# -*- coding: utf-8 -*-
"""Interaction analysis: how each method/lever behaves under each instance condition.

Reads tables/master_1560.csv (produced by analyze_all.py) and writes
  tables/T14_gain_by_condition.*   method x condition mean gain and win rate vs V5u
  tables/T15_variance_explained.*  eta^2 (one-way) and incremental R^2 per factor, per lever
  tables/T16_cell_best.*           best method in each (m,K,kappa) cell
  tables/T17_components_by_cell.*  the five levers measured inside each cell
  tables/T18_negative_cases.*      profile of the instances where retrieve-first hurts
  tables/T19_niche.*               where each method is strictly best among all non-MILP
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
T = os.path.join(ROOT, "data", "tables")
TOL = 1e-9

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 100)


def md(df, floatfmt="%.3f"):
    def fmt(v):
        if isinstance(v, float):
            return floatfmt % v
        return str(v)
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def save(df, name, floatfmt="%.3f"):
    df.to_csv(os.path.join(T, name + ".csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(T, name + ".md"), "w", encoding="utf-8") as f:
        f.write(md(df, floatfmt) + "\n")


def gain(df, col, ref):
    return (df[ref] - df[col]) / df[ref] * 100.0


def eta2(y, g):
    """one-way eta^2 of grouping g on y."""
    y = np.asarray(y, float)
    g = np.asarray(g)
    ok = ~np.isnan(y)
    y, g = y[ok], g[ok]
    sst = ((y - y.mean()) ** 2).sum()
    if sst <= 0:
        return 0.0
    ssb = 0.0
    for lev in np.unique(g):
        yy = y[g == lev]
        ssb += len(yy) * (yy.mean() - y.mean()) ** 2
    return ssb / sst


def dummies(s):
    """drop-first dummy matrix for a categorical series."""
    lev = sorted(pd.unique(s.astype(str)))
    cols = []
    for l in lev[1:]:
        cols.append((np.asarray(s.astype(str)) == l).astype(float))
    return np.column_stack(cols) if cols else np.zeros((len(s), 0))


def r2_of(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    sst = ((y - y.mean()) ** 2).sum()
    return 1.0 - (res ** 2).sum() / sst


def main():
    m = pd.read_csv(os.path.join(T, "master_1560.csv"))
    m["Bbin"] = pd.cut(m["B"], [0, 1, 2, 4, 8, 10 ** 6],
                       labels=["B=1", "B=2", "B=3-4", "B=5-8", "B>8"])
    m["Nbin"] = pd.cut(m["N"], [30, 60, 100, 160, 300, 600, 1300],
                       labels=["35-60", "61-100", "101-160", "161-300", "301-600", "601-1220"])
    m["cell"] = m["m"].astype(str) + "/" + m["K"].astype(str) + "/" + m["kappa"].astype(str)

    # ---------------------------------------------------------------- levers
    m["L_gate"] = gain(m, "V5u", "ref")                 # the gate change itself
    m["L_port"] = gain(m, "V5u", "Rinf_u")              # adding the 6-rule portfolio
    m["L_guard"] = gain(m, "V5", "V5u")                 # adding the guard
    m["L_roll"] = gain(m, "cmax_osra", "ref")           # one-step rollout
    m["L_sa"] = gain(m, "cmax_sa", "ref")               # SA on the official gate
    m["L_sar"] = gain(m, "cmax_sar", "Rinf_u")          # SA on the retrieve-first start
    m["L_comb"] = gain(m, "V5u_sar", "V5u")             # union of gate + search
    LEVERS = [("gate (retr vs 0.5B)", "L_gate"),
              ("+ rule portfolio", "L_port"),
              ("+ guard", "L_guard"),
              ("rollout (OSRA)", "L_roll"),
              ("SA (official gate)", "L_sa"),
              ("SA on retr start", "L_sar"),
              ("union gate+SA", "L_comb")]
    METHODS = [("V0", "V0", "ref"), ("OSRA", "cmax_osra", "ref"), ("SA", "cmax_sa", "ref"),
               ("MWKR+retr", "Rinf_u", "ref"), ("V5u", "V5u", "ref"), ("V5", "V5", "ref"),
               ("SA+retr", "cmax_sar", "ref"), ("min(V5,SA+retr)", "V5u_sar", "ref")]

    # ---------------------------------------------------------------- T14
    rows = []
    for lab, col, ref in METHODS:
        g = gain(m, col, ref)
        for fac in ["m", "K", "kappa", "Bbin", "nf", "Nbin", "design"]:
            for lev, d in m.groupby(fac, observed=True):
                idx = d.index
                rows.append({"method": lab, "factor": fac, "level": str(lev), "n": len(d),
                             "mean_%": g.loc[idx].mean(), "median_%": g.loc[idx].median(),
                             "win_vs_V5u_%": (m.loc[idx, col] < m.loc[idx, "V5u"] - TOL).mean() * 100,
                             "lose_vs_V5u_%": (m.loc[idx, col] > m.loc[idx, "V5u"] + TOL).mean() * 100})
    t14 = pd.DataFrame(rows).round(3)
    save(t14, "T14_gain_by_condition")

    # ---------------------------------------------------------------- T15
    rows = []
    for lab, col in [("gate (retr vs 0.5B)", "L_gate"), ("+ rule portfolio", "L_port"),
                     ("+ guard", "L_guard"), ("rollout (OSRA)", "L_roll"),
                     ("SA (official gate)", "L_sa"), ("SA on retr start", "L_sar"),
                     ("union gate+SA", "L_comb")]:
        y = m[col].to_numpy(float)
        r = {"lever": lab, "mean_%": y.mean(), "sd": y.std(ddof=1),
             "min_%": y.min(), "max_%": y.max()}
        for fac in ["m", "K", "kappa", "Bbin", "n", "nf", "design"]:
            r["eta2_" + fac] = eta2(y, m[fac].astype(str))
        r["eta2_logN"] = eta2(y, pd.qcut(np.log(m["N"]), 6, duplicates="drop").astype(str))
        X = np.column_stack([dummies(m[c]) for c in ["m", "K", "kappa", "Bbin", "n", "nf"]]
                            + [np.log(m["N"].to_numpy(float))])
        r["R2_joint"] = r2_of(y, X)
        base = r["R2_joint"]
        for fac in ["m", "K", "kappa", "Bbin", "n", "nf"]:
            cols = [dummies(m[c]) for c in ["m", "K", "kappa", "Bbin", "n", "nf"] if c != fac]
            cols.append(np.log(m["N"].to_numpy(float)))
            r["dR2_" + fac] = base - r2_of(y, np.column_stack(cols))
        cols = [dummies(m[c]) for c in ["m", "K", "kappa", "Bbin", "n", "nf"]]
        r["dR2_logN"] = base - r2_of(y, np.column_stack(cols))
        rows.append(r)
    t15 = pd.DataFrame(rows).round(3)
    save(t15, "T15_variance_explained")

    # ---------------------------------------------------------------- T16
    rows = []
    for cell, d in m.groupby("cell"):
        if len(d) < 15:
            continue
        gm = {lab: gain(d, col, ref).mean() for lab, col, ref in METHODS}
        gs = {lab: v for lab, v in gm.items() if lab != "min(V5,SA+retr)"}
        gg = {lab: gm[lab] for lab in ("MWKR+retr", "V5u", "V5", "SA+retr")}
        best = max(gs, key=gs.get)
        rows.append({"cell": cell, "n": len(d), "N_med": d["N"].median(),
                     "B_med": d["B"].median(),
                     "best_single": best, "best_gain_%": gs[best],
                     "spread_pp": max(gs.values()) - min(gs.values()),
                     "spread_gate_pp": max(gg.values()) - min(gg.values()),
                     **{lab: gm[lab] for lab in gm}})
    t16 = pd.DataFrame(rows).round(2)
    order = sorted(t16["cell"], key=lambda s: tuple(int(x) for x in s.split("/")))
    t16 = t16.set_index("cell").loc[order].reset_index()
    save(t16, "T16_cell_best")

    # ---------------------------------------------------------------- T17
    rows = []
    for cell, d in m.groupby("cell"):
        if len(d) < 15:
            continue
        r = {"cell": cell, "n": len(d)}
        for lab, col in LEVERS:
            r[lab] = d[col].mean()
        rows.append(r)
    t17 = pd.DataFrame(rows).round(2)
    t17 = t17.set_index("cell").loc[order].reset_index()
    save(t17, "T17_components_by_cell", "%.2f")

    # ---------------------------------------------------------------- T18
    neg = m[m["L_gate"] < -TOL].copy()
    rows = []
    for fac in ["m", "K", "kappa", "Bbin", "Nbin", "design"]:
        tot = m.groupby(fac, observed=True).size()
        hit = neg.groupby(fac, observed=True).size()
        for lev in tot.index:
            rows.append({"factor": fac, "level": str(lev), "n": int(tot[lev]),
                         "negative": int(hit.get(lev, 0)),
                         "rate_%": 100.0 * hit.get(lev, 0) / tot[lev]})
    t18 = pd.DataFrame(rows).round(2)
    save(t18, "T18_negative_cases")
    cols = ["point", "seed", "design", "N", "n", "k", "m", "K", "kappa", "B", "nf",
            "ref", "V5u", "cmax_sar", "L_gate"]
    neg[cols].round(3).to_csv(os.path.join(T, "T18_negative_rows.csv"), index=False,
                              encoding="utf-8-sig")

    # ---------------------------------------------------------------- T19
    cand = {"V0": m["V0"], "OSRA": m["cmax_osra"], "SA": m["cmax_sa"],
            "MWKR+retr": m["Rinf_u"], "V5u": m["V5u"], "SA+retr": m["cmax_sar"]}
    C = pd.DataFrame(cand)
    best = C.min(axis=1)
    rows = []
    for lab in cand:
        uniq = (C[lab] <= best + TOL) & (C.drop(columns=[lab]).min(axis=1) > best + TOL)
        r = {"method": lab, "unique_best_%": uniq.mean() * 100,
             "ties_best_%": (C[lab] <= best + TOL).mean() * 100}
        for fac in ["K", "m"]:
            for lev, d in m.groupby(fac, observed=True):
                r["%s=%s" % (fac, lev)] = uniq.loc[d.index].mean() * 100
        rows.append(r)
    t19 = pd.DataFrame(rows).round(2)
    save(t19, "T19_niche")

    # ---------------------------------------------------------------- print
    print("=== T15 lever sensitivity (eta^2 by factor; dR2 = unique contribution) ===")
    show = ["lever", "mean_%", "sd", "R2_joint", "eta2_m", "eta2_K", "eta2_kappa",
            "eta2_Bbin", "eta2_logN", "dR2_m", "dR2_K", "dR2_kappa", "dR2_Bbin", "dR2_logN"]
    print(t15[show].to_string(index=False))

    print("\n=== T16 cells (mean Cmax; lower is better) ===")
    print(t16.to_string(index=False))

    print("\n=== T17 levers by cell ===")
    print(t17.to_string(index=False))

    print("\n=== T18 negative cases (retr hurts) ===")
    print(t18[t18["negative"] > 0].to_string(index=False))

    print("\n=== T19 niche ===")
    print(t19.to_string(index=False))

    print("\n=== T14 selected: by m / K / kappa ===")
    for fac in ["m", "K", "kappa"]:
        p = t14[t14["factor"] == fac].pivot(index="method", columns="level", values="mean_%")
        print("\n--", fac, "\n", p.to_string())


if __name__ == "__main__":
    main()
