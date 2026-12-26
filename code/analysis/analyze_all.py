# -*- coding: utf-8 -*-
"""Full offline analysis of the four-round experiment package (2026-12-01).

Inputs (read-only):
  data/
      results_m1_{fcfs,spt,lpt,mwkr,deadline,rnd}.csv   6 rules, official gate + retrieve-first gate
      results_sa_budget.csv                             SA on the official gate, OSRA-matched budget
      results_sa_budget_retr.csv                        SA on the retrieve-first gate (same budget)
      osra_evals.csv                                    one-step rollout + its DES counts
      results_milp2.csv, results_milp22.csv             two independent 300 s Gurobi runs
      results_full_fixed.csv                            6 plain rules + per-instance LB (correct utils)
      results_r999.csv                                  MWKR, retrieve-first gate
      instances_all/*.json                              instance bodies (de-duplication)

Outputs: data/tables/*.csv, data/tables/*.md  (figures: make_figures.py)

Definitions
-----------
ref        MWKR under the official gate = the DES schedule the MILP is warm started from.
gain%      (ref - method) / ref * 100 per instance, then averaged.
V0         min over the six plain rules (official gate).
MWKR+retr  MWKR ordering, retrieve-first gate; "no guard" = 1 DES, "guard" = 2 DES.
V5         min over the six rules, each with the retrieve-first gate.
SA         simulated annealing, budget = OSRA's DES count on that instance.
SA+retr    the same SA started from MWKR+retr instead of MWKR.
LB         per-instance valid lower bound.
MILP       best incumbent of the two 300 s runs (the LP bound is bit-identical between them).
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
D1 = os.path.join(ROOT, "data")
D2 = os.path.join(ROOT, "data")
DP = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "data", "tables")
os.makedirs(OUT, exist_ok=True)

BASES = ["FCFS", "SPT", "LPT", "MWKR", "DEADLINE", "RND"]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 100)
TOL = 1e-9
MILP_TOL = 1e-3      # solver feasibility noise is <=5e-5 on makespans of ~300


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
    df.to_csv(os.path.join(OUT, name + ".csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(OUT, name + ".md"), "w", encoding="utf-8") as f:
        f.write(md(df, floatfmt) + "\n")


def imp(df, col, ref="ref"):
    return (df[ref] - df[col]) / df[ref] * 100.0


# --------------------------------------------------------------------------- load
def load_m1():
    rows = []
    for b in BASES:
        d = pd.read_csv(os.path.join(D1, "results_m1_%s.csv" % b.lower()))
        assert (d["viol"] == 0).all(), "violations in m1_%s" % b
        assert (d["status"] == "OK").all() if "status" in d else True
        d = d[["point", "seed", "cmax", "cmax_base", "cmax_rollout", "guard_used"]].copy()
        d["base"] = b
        rows.append(d)
    long = pd.concat(rows, ignore_index=True)
    gate = long.pivot(index=["point", "seed"], columns="base", values="cmax")
    plain = long.pivot(index=["point", "seed"], columns="base", values="cmax_base")
    rollout = long.pivot(index=["point", "seed"], columns="base", values="cmax_rollout")
    g = long.pivot(index=["point", "seed"], columns="base", values="guard_used")
    gate.columns = ["gate_" + c for c in gate.columns]
    plain.columns = ["plain_" + c for c in plain.columns]
    rollout.columns = ["roll_" + c for c in rollout.columns]
    g.columns = ["guard_" + c for c in g.columns]
    return pd.concat([gate, rollout, plain, g], axis=1).reset_index()


def dedup_map():
    """content hash -> keep flag (identical bodies ignoring name/source_*)."""
    inst = os.path.join(ROOT, "data", "instances_all")
    rows = []
    for f in os.listdir(inst):
        if not f.endswith(".json"):
            continue
        d = json.load(open(os.path.join(inst, f), encoding="utf-8"))
        body = {k: v for k, v in d.items() if k not in ("name", "source_point", "source_seed")}
        rows.append(dict(point=d["source_point"], seed=int(d["source_seed"]),
                         hash=hashlib.md5(json.dumps(body, sort_keys=True).encode()).hexdigest()))
    df = pd.DataFrame(rows).sort_values(["point", "seed"]).reset_index(drop=True)
    df["group_size"] = df.groupby("hash")["point"].transform("size")
    df["keep"] = ~df.duplicated(subset=["hash"], keep="first")
    return df


def load_milp():
    a = pd.read_csv(os.path.join(D2, "results_milp2.csv"))
    b = pd.read_csv(os.path.join(D2, "results_milp22.csv"))
    K = ["source_point", "source_seed"]
    a = a[a.status != "SKIPPED_N"].set_index(K).sort_index().add_suffix("_r1")
    b = b[b.status != "SKIPPED_N"].set_index(K).sort_index().add_suffix("_r2")
    j = a.join(b, how="inner")
    j.index.names = ["point", "seed"]
    j = j.reset_index()
    # reproducibility checks: LP bound and instance data must be identical
    assert np.allclose(j.bound_r1, j.bound_r2), "bound differs between the two MILP runs"
    assert np.allclose(j.des_cmax_r1, j.des_cmax_r2), "DES makespan differs between runs"
    assert (j.violations_r1 == 0).all() and (j.violations_r2 == 0).all()
    j["obj"] = np.minimum(j.obj_r1, j.obj_r2)
    j["run_best"] = np.where(j.obj_r1 < j.obj_r2 - TOL, 1, np.where(j.obj_r2 < j.obj_r1 - TOL, 2, 0))
    j["status"] = np.where((j.status_r1 == "OPTIMAL") | (j.status_r2 == "OPTIMAL"),
                           "OPTIMAL", "TIME_LIMIT")
    j["bound"] = np.maximum(j.bound_r1, j.bound_r2)
    j["gap_pct"] = (j.obj - j.bound) / j.obj.abs() * 100
    j["nodes"] = np.where(j.run_best == 2, j.nodes_r2, j.nodes_r1)
    j["des_cmax"] = j["des_cmax_r1"]
    j["lb"] = j["lb_r1"]
    keep = ["point", "seed", "status", "obj", "bound", "gap_pct", "des_cmax", "lb",
            "nodes", "phase1_sec_r1", "phase1_sec_r2", "runtime_r1", "runtime_r2",
            "status_r1", "status_r2", "obj_r1", "obj_r2", "nodes_r1", "nodes_r2", "run_best"]
    return j[keep]


def build_master():
    mw = pd.read_csv(os.path.join(D1, "results_m1_mwkr.csv"))
    meta = mw[["point", "seed", "design", "N", "n", "k", "m", "K", "kappa", "B", "nf"]].copy()
    m = meta.merge(load_m1(), on=["point", "seed"], how="left")
    m["ref"] = m["plain_MWKR"]
    # the guard can only help: it replaces a decision with the other feasible one
    for b in BASES:
        assert (m["gate_" + b] <= m["plain_" + b] + TOL).all(), "guard hurt %s" % b
        assert (m["gate_" + b] <= m["roll_" + b] + TOL).all(), "guard hurt %s (roll)" % b

    ev = pd.read_csv(os.path.join(D1, "osra_evals.csv"))
    assert (ev["algo"] == "OSRA").all()
    sa = pd.read_csv(os.path.join(D1, "results_sa_budget.csv"))
    sar = pd.read_csv(os.path.join(D1, "results_sa_budget_retr.csv"))
    for d, lab in ((sa, "SA"), (sar, "SA+retr")):
        assert (d["viol"] == 0).all() and (d["status"] == "OK").all(), lab
    assert (sar["gate"] == "retr").all()
    m = m.merge(ev[["point", "seed", "cmax_osra", "evals"]], on=["point", "seed"], how="left")
    m = m.merge(sa[["point", "seed", "cmax_sa", "cmax_mwkr", "evals", "budget", "n_accept"]]
                .rename(columns={"evals": "evals_sa", "budget": "budget_sa", "n_accept": "acc_sa"}),
                on=["point", "seed"], how="left")
    m = m.merge(sar[["point", "seed", "cmax_sa", "cmax_start", "evals", "budget", "n_accept",
                     "start_eq_mwkr", "best_50", "best_100", "best_200", "best_400", "best_800",
                     "best_1600"]]
                .rename(columns={"cmax_sa": "cmax_sar", "evals": "evals_sar", "budget": "budget_sar",
                                 "n_accept": "acc_sar"}),
                on=["point", "seed"], how="left")
    assert (m["cmax_mwkr"] == m["ref"]).all(), "SA start != MWKR"
    # budget: SA gets the same DES count as OSRA (its start counts as evaluation 1)
    assert (m["evals_sar"] == m["evals_sa"]).all(), "the two SA runs got different budgets"
    assert (m["budget_sa"] == m["budget_sar"]).all()
    assert (m["evals_sa"] == m["budget_sa"] + 1).all(), "SA evals != budget+1"
    assert ((m["budget_sa"] - m["evals"]).abs() <= 1).all(), "SA budget != OSRA evals"

    m["V0"] = m[["plain_" + b for b in BASES]].min(axis=1)
    m["V5"] = m[["gate_" + b for b in BASES]].min(axis=1)
    m["Rinf"] = m["gate_MWKR"]          # MWKR + retrieve-first, with guard   (2 DES)
    m["Rinf_u"] = m["roll_MWKR"]        # MWKR + retrieve-first, no guard      (1 DES)
    m["V5u"] = m[["roll_" + b for b in BASES]].min(axis=1)                  # 6 DES
    m["V5_V0"] = m[["V5", "V0"]].min(axis=1)
    m["best_all"] = m[["V5", "V0", "cmax_osra", "cmax_sa", "cmax_sar", "V5u"]].min(axis=1)

    # SA+retr must start from the unguarded retrieve-first MWKR schedule
    assert (m["cmax_start"] == m["Rinf_u"]).all(), "SA+retr start != MWKR+retr"
    m["V5u_sar"] = m[["V5u", "cmax_sar"]].min(axis=1)

    mil = load_milp()
    mil_lb = mil[["point", "seed", "lb"]].rename(columns={"lb": "lb_milp"})
    mil_des = mil[["point", "seed", "des_cmax"]]
    m = m.merge(mil.drop(columns=["des_cmax", "lb"]), on=["point", "seed"], how="left")
    has = m["obj"].notna()
    assert (m.loc[has, "obj"] >= m.loc[has, "bound"] - 1e-6).all(), "obj < bound"
    chk_des = m[["point", "seed", "ref"]].merge(mil_des, on=["point", "seed"], how="left")
    okd = chk_des["des_cmax"].notna()
    assert np.allclose(chk_des.loc[okd, "ref"], chk_des.loc[okd, "des_cmax"]), "MILP DES != MWKR"
    m["best_all_milp"] = m[["best_all", "obj"]].min(axis=1)

    lb = pd.read_csv(os.path.join(DP, "results_full_fixed.csv"))
    lb = lb[lb["algo"] == "MWKR"][["point", "seed", "lb"]]
    m = m.merge(lb, on=["point", "seed"], how="left")
    assert m["lb"].notna().all(), "missing LB"
    chk = m.merge(mil_lb, on=["point", "seed"], how="left")
    ok = chk["lb_milp"].notna()
    assert np.allclose(chk.loc[ok, "lb"], chk.loc[ok, "lb_milp"]), "two LB versions differ"

    m = m.merge(dedup_map()[["point", "seed", "hash", "keep", "group_size"]],
                on=["point", "seed"], how="left")
    assert m["keep"].notna().all()
    return m


# --------------------------------------------------------------------------- tables
def t0_summary(m):
    """One table with every non-MILP method (the observation table)."""
    M = [("FCFS (official gate)", "plain_FCFS", 1),
         ("SPT (official gate)", "plain_SPT", 1),
         ("LPT (official gate)", "plain_LPT", 1),
         ("MWKR (official gate) = ref", "ref", 1),
         ("DEADLINE (official gate)", "plain_DEADLINE", 1),
         ("RND (official gate)", "plain_RND", 1),
         ("V0 = min(6 rules, official)", "V0", 6),
         ("OSRA (one-step rollout)", "cmax_osra", m["evals"].mean()),
         ("SA (official gate)", "cmax_sa", m["evals_sa"].mean()),
         ("MWKR + retrieve-first", "Rinf_u", 1),
         ("MWKR + retrieve-first + guard", "Rinf", 2),
         ("V5 = min(6 rules, retrieve)", "V5u", 6),
         ("V5 + guard", "V5", 12),
         ("SA + retrieve-first", "cmax_sar", m["evals_sar"].mean()),
         ("min(V5, SA+retrieve)", "V5u_sar", m["evals"].mean() + 6),
         ("min(V5, V0)", "V5_V0", 12),
         ("best of all non-MILP", "best_all", m["evals"].mean() * 2 + 18)]
    rows = []
    for lab, col, cost in M:
        v = pd.Series(0.0, index=m.index) if col == "ref" else imp(m, col)
        rows.append({"method": lab, "DES/inst": cost,
                     "mean_%": v.mean(), "median_%": v.median(),
                     "p10_%": v.quantile(.1), "p90_%": v.quantile(.9), "max_%": v.max(),
                     "win%": (m[col] < m["ref"] - TOL).mean() * 100,
                     "tie%": (np.abs(m[col] - m["ref"]) <= TOL).mean() * 100,
                     "loss%": (m[col] > m["ref"] + TOL).mean() * 100})
    t = pd.DataFrame(rows)
    t["DES/inst"] = t["DES/inst"].round(1)
    return t.round(3)


def t1_methods(m):
    M = [("MWKR", "ref", 1), ("SPT", "plain_SPT", 1), ("LPT", "plain_LPT", 1),
         ("FCFS", "plain_FCFS", 1), ("DEADLINE", "plain_DEADLINE", 1), ("RND", "plain_RND", 1),
         ("V0", "V0", 6), ("OSRA", "cmax_osra", m["evals"].mean()),
         ("SA", "cmax_sa", m["evals_sa"].mean()),
         ("MWKR+retr (no guard)", "Rinf_u", 1), ("MWKR+retr (guard)", "Rinf", 2),
         ("V5 (no guard)", "V5u", 6), ("V5 (guard)", "V5", 12),
         ("SA+retr", "cmax_sar", m["evals_sar"].mean()),
         ("min(V5,SA+retr)", "V5u_sar", m["evals"].mean() + 6),
         ("min(V5,V0)", "V5_V0", 12),
         ("best of all", "best_all", m["evals"].mean() * 2 + 18)]
    rows = []
    for lab, col, cost in M:
        v = pd.Series(0.0, index=m.index) if col == "ref" else imp(m, col)
        rows.append({"method": lab, "mean_%": v.mean(), "median_%": v.median(),
                     "p10_%": v.quantile(.1), "p90_%": v.quantile(.9), "max_%": v.max(),
                     "wins": int((m[col] < m["ref"] - TOL).sum()),
                     "ties": int((np.abs(m[col] - m["ref"]) <= TOL).sum()),
                     "losses": int((m[col] > m["ref"] + TOL).sum()),
                     "DES/inst": cost, "rank_mean": np.nan})
    t = pd.DataFrame(rows)
    rank_cols = {"MWKR": "ref", "SPT": "plain_SPT", "LPT": "plain_LPT", "FCFS": "plain_FCFS",
                 "DEADLINE": "plain_DEADLINE", "RND": "plain_RND", "V0": "V0",
                 "OSRA": "cmax_osra", "SA": "cmax_sa", "MWKR+retr": "Rinf", "V5": "V5",
                 "SA+retr": "cmax_sar"}
    rk = pd.DataFrame({k: m[c] for k, c in rank_cols.items()}).rank(axis=1, method="average")
    for lab in rank_cols:
        t.loc[t["method"] == lab, "rank_mean"] = rk.mean()[lab]
    t["rank_mean"] = t["rank_mean"].round(2)
    t["DES/inst"] = t["DES/inst"].round(1)
    return t


def t2_blocks(m):
    m = m.copy()
    for lab, col in [("V0", "V0"), ("OSRA", "cmax_osra"), ("SA", "cmax_sa"),
                     ("MWKR+retr", "Rinf_u"), ("V5", "V5u"), ("SA+retr", "cmax_sar")]:
        m["i_" + lab] = imp(m, col)
    g = m.groupby("design").agg(n=("ref", "size"), N_med=("N", "median"),
                                rows_dedup=("keep", "sum"))
    for lab in ["V0", "OSRA", "SA", "MWKR+retr", "V5", "SA+retr"]:
        g[lab] = m.groupby("design")["i_" + lab].mean()
    return g.reset_index().round(3)


def t3_lbgap(m):
    g = m[m["obj"].notna()].copy()
    rows = []
    for lab, col in [("MWKR", "ref"), ("V0", "V0"), ("OSRA", "cmax_osra"), ("SA", "cmax_sa"),
                     ("MWKR+retr", "Rinf_u"), ("V5 (no guard)", "V5u"), ("V5 (guard)", "V5"),
                     ("SA+retr", "cmax_sar"), ("MILP incumbent", "obj"),
                     ("best of all", "best_all_milp")]:
        v = (g[col] - g["lb"]) / g["lb"] * 100
        rows.append({"method": lab, "mean_%": v.mean(), "median_%": v.median(),
                     "p90_%": v.quantile(.9),
                     "<=1%": int((v <= 1).sum()), "<=5%": int((v <= 5).sum()),
                     "==LB": int((v <= 1e-6).sum())})
    return pd.DataFrame(rows).round(3)


def t4_milp(m):
    g = m[m["obj"].notna()].copy()
    rows = []
    for dp, d in list(g.groupby("design")) + [("ALL", g)]:
        dd = (d.ref - d.obj) / d.obj * 100
        rows.append({"block": dp, "n": len(d),
                     "OPT_r1": int((d.status_r1 == "OPTIMAL").sum()),
                     "OPT_r2": int((d.status_r2 == "OPTIMAL").sum()),
                     "OPT_best": int((d.status == "OPTIMAL").sum()),
                     "N_min": d["N"].min(), "N_max": d["N"].max(),
                     "med_gap%": d.gap_pct.median(),
                     "med_DES_over_MILP%": dd.median(), "mean_DES_over_MILP%": dd.mean(),
                     "MILP better": int((d.obj < d.ref - MILP_TOL).sum()),
                     "tie": int((np.abs(d.obj - d.ref) <= MILP_TOL).sum()),
                     "MILP worse": int((d.obj > d.ref + MILP_TOL).sum()),
                     "run1_improved": int((d.obj_r1 < d.ref - MILP_TOL).sum()),
                     "run2_improved": int((d.obj_r2 < d.ref - MILP_TOL).sum()),
                     "run2 improved": int((d.obj_r2 < d.obj_r1 - MILP_TOL).sum())})
    return pd.DataFrame(rows).round(3)


def t4b_repro(m):
    g = m[m["obj"].notna()].copy()
    rows = []
    for dp, d in list(g.groupby("design")) + [("ALL", g)]:
        rows.append({"block": dp, "n": len(d),
                     "obj_differs": int((np.abs(d.obj_r1 - d.obj_r2) > 1e-6).sum()),
                     "status_upgraded": int(((d.status_r1 == "TIME_LIMIT") & (d.status_r2 == "OPTIMAL")).sum()),
                     "mean_abs_diff": np.abs(d.obj_r1 - d.obj_r2).mean(),
                     "max_abs_diff": np.abs(d.obj_r1 - d.obj_r2).max(),
                     "best_of_2_mean%": ((d.ref - d.obj) / d.obj * 100).mean(),
                     "run1_mean%": ((d.ref - d.obj_r1) / d.obj_r1 * 100).mean(),
                     "run2_mean%": ((d.ref - d.obj_r2) / d.obj_r2 * 100).mean()})
    return pd.DataFrame(rows).round(3)


def t5_stats(m):
    pairs = [("V5u", "ref"), ("Rinf_u", "ref"), ("V5u", "V0"), ("V5u", "Rinf_u"), ("Rinf", "ref"),
             ("V5", "ref"),
             ("cmax_osra", "ref"), ("cmax_sa", "ref"), ("cmax_sar", "ref"), ("V0", "ref"),
             ("cmax_sar", "cmax_sa"), ("V5u", "cmax_sar"), ("V5u_sar", "V5u"),
             ("cmax_sar", "cmax_osra"), ("cmax_sa", "cmax_osra"), ("V5", "V5u"),
             ("obj", "V5u"), ("obj", "ref"), ("obj", "cmax_sar")]
    rows = []
    for a, b in pairs:
        if a not in m or b not in m:
            continue
        v = m[[a, b]].dropna()
        d = (v[b] - v[a]) / v[b] * 100
        tol = MILP_TOL if (a == "obj" or b == "obj") else TOL
        nz = d[np.abs(d) > 1e-12]
        w = stats.wilcoxon(v[a], v[b]) if nz.size else None
        rows.append({"A": a, "B": b, "n": len(v), "mean_gain%": d.mean(), "median_gain%": d.median(),
                     "A better": int((d > tol).sum()), "tie": int((np.abs(d) <= tol).sum()),
                     "A worse": int((d < -tol).sum()), "wilcoxon_p": w.pvalue if w else np.nan})
    t = pd.DataFrame(rows)
    t["wilcoxon_p"] = ["%.3g" % p for p in t["wilcoxon_p"]]
    return t.round(4)


def t6_friedman(m, dedup=False, with_sar=True):
    cols = {"MWKR": "ref", "SPT": "plain_SPT", "LPT": "plain_LPT", "FCFS": "plain_FCFS",
            "DEADLINE": "plain_DEADLINE", "RND": "plain_RND", "V0": "V0", "OSRA": "cmax_osra",
            "SA": "cmax_sa", "MWKR+retr": "Rinf", "V5": "V5"}
    if with_sar:
        cols["SA+retr"] = "cmax_sar"
    d = m[m["keep"]] if dedup else m
    X = pd.DataFrame({k: d[c] for k, c in cols.items()})
    st, p = stats.friedmanchisquare(*[X[c].values for c in X.columns])
    ranks = X.rank(axis=1, method="average").mean().sort_values()
    n, k = X.shape
    q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2.0)
    cd = q * np.sqrt(k * (k + 1) / (6.0 * n))
    return st, p, ranks, k, n, cd, q


def t7_factors(m):
    m = m.copy()
    m["i5"] = imp(m, "V5")
    m["Bb"] = pd.cut(m["B"], [0, 1, 2, 4, 8, 10 ** 6],
                     labels=["B=1", "B=2", "B=3-4", "B=5-8", "B>8"])
    out = []
    for f in ["m", "K", "kappa", "nf", "Bb"]:
        g = m.groupby(f, observed=True).agg(n=("i5", "size"), V5_mean=("i5", "mean"),
                                            zero_share=("i5", lambda s: (s < TOL).mean() * 100))
        g = g.reset_index().rename(columns={f: "level"})
        g.insert(0, "factor", f)
        out.append(g)
    t = pd.concat(out, ignore_index=True).round(2)
    mat = m.pivot_table(index="m", columns="Bb", values="i5", aggfunc="mean", observed=True)
    cnt = m.pivot_table(index="m", columns="Bb", values="i5", aggfunc="size", observed=True)
    return t, mat, cnt


def t8_mechanism():
    thr = pd.read_csv(os.path.join(DP, "results_full_fixed.csv"))
    thr = thr[thr["algo"] == "MWKR"]
    rin = pd.read_csv(os.path.join(DP, "results_r999.csv"))
    a = thr[["point", "seed", "m", "B", "N", "cmax", "block", "starve", "store_mean", "turnover"]]
    b = rin[["point", "seed", "cmax", "block", "starve", "store_mean", "turnover"]]
    j = a.merge(b, on=["point", "seed"], suffixes=("_t", "_r"))
    j["imp"] = (j.cmax_t - j.cmax_r) / j.cmax_t * 100
    g = j.groupby("m").agg(n=("imp", "size"), imp_pct=("imp", "mean"),
                           store_thresh=("store_mean_t", "mean"), store_retr=("store_mean_r", "mean"),
                           turn_thresh=("turnover_t", "mean"), turn_retr=("turnover_r", "mean"),
                           block_thresh=("block_t", "mean"), block_retr=("block_r", "mean"))
    return g.reset_index().round(2), j


def t13_sa_retr(m):
    """SA on the retrieve-first gate: where does the search actually help?"""
    m = m.copy()
    m["own"] = (m["cmax_start"] - m["cmax_sar"]) / m["cmax_start"] * 100
    m["own_thr"] = (m["cmax_mwkr"] - m["cmax_sa"]) / m["cmax_mwkr"] * 100
    m["vs_ref"] = imp(m, "cmax_sar")
    # (a) by K on the two largest N values, where budget is big and equal inside each N
    rows = []
    for N, d in m.groupby("N"):
        if len(d) < 30:
            continue
        for K, dd in d.groupby("K"):
            rows.append({"N": N, "K": K, "n": len(dd),
                         "budget_med": dd.evals_sar.median(),
                         "own_mean%": dd["own"].mean(), "own_med%": dd["own"].median(),
                         "untouched%": (dd["own"] < TOL).mean() * 100,
                         "own_max%": dd["own"].max(),
                         "vs_ref%": dd["vs_ref"].mean(),
                         "V5_mean%": imp(dd, "V5u").mean()})
    byN = pd.DataFrame(rows).round(3)
    # (b) marginal splits
    rows = []
    for f in ["K", "kappa", "m", "nf", "design"]:
        for lev, d in m.groupby(f):
            rows.append({"factor": f, "level": lev, "n": len(d),
                         "own_mean%": d["own"].mean(),
                         "untouched%": (d["own"] < TOL).mean() * 100,
                         "own_max%": d["own"].max(),
                         "own_thr_mean%": d["own_thr"].mean(),
                         "vs_V5u_pp": imp(d, "cmax_sar").mean() - imp(d, "V5u").mean()})
    fac = pd.DataFrame(rows).round(3)
    # (c) anytime, two views: all rows with budget >= k, and the fixed cohort budget >= 1600
    rows = []
    for k in [50, 100, 200, 400, 800, 1600]:
        col = "best_%d" % k
        d = m[m.evals_sar >= k]
        gain = (d["cmax_start"] - d[col]) / d["cmax_start"] * 100
        still = (d[col] > d["cmax_sar"] + TOL).mean() * 100
        coh = m[m.evals_sar >= 1600]
        rows.append({"evals": k, "n_ge_k": len(d), "gain_all_ge_k%": gain.mean(),
                     "improve_after_k%": still,
                     "n_cohort": len(coh),
                     "gain_cohort%": ((coh["cmax_start"] - coh[col]) / coh["cmax_start"] * 100).mean(),
                     "cohort_improve_after_k%": (coh[col] > coh["cmax_sar"] + TOL).mean() * 100})
    best = pd.DataFrame(rows).round(3)
    # (c2) own gain by budget bin
    rows = []
    m["bin"] = pd.cut(m["evals_sar"], [0, 60, 150, 400, 1000, 2000, 3000],
                      labels=["<=60", "61-150", "151-400", "401-1000", "1001-2000", ">2000"])
    for b, d in m.groupby("bin", observed=True):
        rows.append({"budget": b, "n": len(d), "N_med": d["N"].median(),
                     "own_mean%": d["own"].mean(), "untouched%": (d["own"] < TOL).mean() * 100})
    binned = pd.DataFrame(rows).round(3)
    # (d) paired SA+retr vs SA(official gate) on the same instances
    d = m[["own", "own_thr", "cmax_sar", "cmax_sa"]]
    pp = (d["own"] - d["own_thr"])
    summary = pd.DataFrame([{
        "n": len(m), "own_retr%": m["own"].mean(), "own_thresh%": m["own_thr"].mean(),
        "pp_diff": pp.mean(),
        "retr_better": int((pp > TOL).sum()), "tie": int((np.abs(pp) <= TOL).sum()),
        "retr_worse": int((pp < -TOL).sum()),
        "sar_vs_v5u_win": int((m.cmax_sar < m.V5u - TOL).sum()),
        "sar_vs_v5u_tie": int((np.abs(m.cmax_sar - m.V5u) <= TOL).sum()),
        "sar_vs_v5u_loss": int((m.cmax_sar > m.V5u + TOL).sum())}]).round(3)
    return byN, fac, best, binned, summary


def t12_bootstrap(m, n_boot=4000, seed=7):
    rng = np.random.default_rng(seed)
    pairs = [("V5u", "V0"), ("V5u", "Rinf_u"), ("V5u", "cmax_osra"), ("V5u", "cmax_sa"),
             ("V5u", "cmax_sar"), ("V0", "cmax_osra"), ("cmax_osra", "cmax_sa"),
             ("Rinf_u", "cmax_osra"), ("cmax_sa", "ref"), ("cmax_sar", "Rinf_u"),
             ("V5u_sar", "V5u")]
    n = len(m)
    rows = []
    for a, b in pairs:
        d = ((m[b] - m[a]) / m[b] * 100).to_numpy()
        idx = rng.integers(0, n, size=(n_boot, n))
        boot = d[idx].mean(axis=1)
        rows.append({"A": a, "B": b, "mean_pp": d.mean(),
                     "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5),
                     "P(gain>0)": (boot > 0).mean()})
    return pd.DataFrame(rows).round(3)


def main():
    m = build_master()
    m.to_csv(os.path.join(OUT, "master_1560.csv"), index=False, encoding="utf-8-sig")
    print("master:", m.shape, "| MILP rows:", int(m["obj"].notna().sum()),
          "| distinct instances:", int(m["keep"].sum()), "| dup files:", int((~m["keep"]).sum()))

    print("\n===== T0 consolidated non-MILP summary =====")
    t0 = t0_summary(m); save(t0, "T0_summary_nonmilp")
    print(t0.to_string(index=False))

    print("\n===== T1 methods =====")
    t1 = t1_methods(m); save(t1, "T1_methods")
    print(t1.to_string(index=False))

    print("\n===== T2 blocks =====")
    t2 = t2_blocks(m); save(t2, "T2_blocks")
    print(t2.to_string(index=False))

    print("\n===== T3 LB gap (MILP attempted rows) =====")
    t3 = t3_lbgap(m); save(t3, "T3_lbgap")
    print(t3.to_string(index=False))

    print("\n===== T4 MILP by block (best of two runs) =====")
    t4 = t4_milp(m); save(t4, "T4_milp")
    print(t4.to_string(index=False))

    print("\n===== T4b MILP reproducibility =====")
    t4b = t4b_repro(m); save(t4b, "T4b_milp_repro")
    print(t4b.to_string(index=False))

    print("\n===== T5 paired stats =====")
    t5 = t5_stats(m); save(t5, "T5_stats")
    print(t5.to_string(index=False))

    print("\n===== T6 Friedman =====")
    for dedup in (False, True):
        st, p, ranks, k, n, cd, q = t6_friedman(m, dedup=dedup)
        print("%s n=%d k=%d chi2=%.1f p=%.3g q=%.4f CD=%.4f" %
              ("dedup" if dedup else "all1560", n, k, st, p, q, cd))
        print(pd.DataFrame({"method": ranks.index, "rank": ranks.values}).round(3).to_string(index=False))
        if dedup:
            save(pd.DataFrame({"method": ranks.index, "rank": ranks.values}).round(3),
                 "T6_friedman_ranks")
            with open(os.path.join(OUT, "T6_friedman.txt"), "w", encoding="utf-8") as f:
                f.write("dedup n=%d k=%d chi2=%.4f p=%.4g q_0.05=%.4f CD=%.4f\n"
                        % (n, k, st, p, q, cd))

    print("\n===== T7 gate-fix factors (V5) =====")
    fac, mat, cnt = t7_factors(m); save(fac, "T7_factors")
    print(fac.to_string(index=False))
    mat.round(2).to_csv(os.path.join(OUT, "T7_matrix_m_B.csv"), encoding="utf-8-sig")
    cnt.to_csv(os.path.join(OUT, "T7_matrix_m_B_counts.csv"), encoding="utf-8-sig")
    with open(os.path.join(OUT, "T7_matrix_m_B.md"), "w", encoding="utf-8") as f:
        f.write("mean V5 improvement [%], rows = m, cols = B\n\n")
        f.write(md(mat.round(2).reset_index(), "%.2f") + "\n\ncounts\n\n")
        f.write(md(cnt.reset_index()) + "\n")
    print(mat.round(2).to_string())

    print("\n===== T8 mechanism (official vs retrieve-first) =====")
    mech, j = t8_mechanism(); save(mech, "T8_mechanism")
    print(mech.to_string(index=False))
    print("starve identically zero: %s" % bool((j.starve_t == 0).all() and (j.starve_r == 0).all()))

    print("\n===== T13 SA + retrieve-first =====")
    byN, facr, best, binned, summ = t13_sa_retr(m)
    save(byN, "T13_sa_retr_by_NK"); print(byN.to_string(index=False))
    save(facr, "T13_sa_retr_factors"); print("\n" + facr.to_string(index=False))
    save(best, "T13_sa_retr_anytime"); print("\n" + best.to_string(index=False))
    save(binned, "T13_sa_retr_budget"); print("\n" + binned.to_string(index=False))
    save(summ, "T13_sa_retr_summary"); print("\n" + summ.to_string(index=False))

    print("\n===== T12 bootstrap =====")
    t12 = t12_bootstrap(m); save(t12, "T12_bootstrap")
    print(t12.to_string(index=False))

    print("\n===== T9 pairwise win-rate =====")
    cols = {"MWKR": "ref", "FCFS": "plain_FCFS", "DEADLINE": "plain_DEADLINE", "V0": "V0",
            "OSRA": "cmax_osra", "SA": "cmax_sa", "MWKR+retr": "Rinf_u", "V5": "V5u",
            "SA+retr": "cmax_sar"}
    names = list(cols)
    out = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            out.loc[a, b] = np.nan if a == b else (m[cols[a]] < m[cols[b]] - TOL).mean() * 100
    out.index.name = "method"
    save(out.reset_index(), "T9_pairwise", "%.0f")
    print(out.round(1).to_string())

    print("\n===== T10 quantiles =====")
    rows = []
    for lab, col in [("MWKR", "ref"), ("V0", "V0"), ("OSRA", "cmax_osra"), ("SA", "cmax_sa"),
                     ("SA+retr", "cmax_sar"), ("MWKR+retr (1 DES)", "Rinf_u"),
                     ("V5 (6 DES)", "V5u"), ("V5 (12 DES)", "V5")]:
        v = pd.Series(0.0, index=m.index) if col == "ref" else imp(m, col)
        q = v.quantile([.1, .25, .5, .75, .9, .95, .99])
        rows.append({"method": lab, "p10": q[.1], "p25": q[.25], "p50": q[.5], "p75": q[.75],
                     "p90": q[.9], "p95": q[.95], "p99": q[.99], "mean": v.mean()})
    t10 = pd.DataFrame(rows).round(2); save(t10, "T10_quantiles")
    print(t10.to_string(index=False))

    print("\n===== T11 by m =====")
    rows = []
    for mm, d in m.groupby("m"):
        r = {"m": mm, "n": len(d)}
        for lab, col in [("V0", "V0"), ("OSRA", "cmax_osra"), ("SA", "cmax_sa"),
                         ("MWKR+retr", "Rinf_u"), ("V5", "V5u"), ("SA+retr", "cmax_sar")]:
            r[lab] = imp(d, col).mean()
        rows.append(r)
    t11 = pd.DataFrame(rows).round(2); save(t11, "T11_by_m")
    print(t11.to_string(index=False))

    print("\n===== extras =====")
    for lab, a, b in [("V5 over V0", "V5u", "V0"), ("V5 over OSRA", "V5u", "cmax_osra"),
                      ("V5 over SA", "V5u", "cmax_sa"), ("SA+retr over SA", "cmax_sar", "cmax_sa"),
                      ("SA+retr over V5", "cmax_sar", "V5u")]:
        d = (m[b] - m[a]) / m[b] * 100
        print("%-20s mean %7.3f  median %7.3f" % (lab, d.mean(), d.median()))
    print("evals       : sum %d mean %.1f median %.0f max %d"
          % (m.evals.sum(), m.evals.mean(), m.evals.median(), m.evals.max()))
    print("V5 == ref on %d/%d ; V5 < ref on %d ; V5 > ref on %d"
          % ((np.abs(m.V5 - m.ref) <= TOL).sum(), len(m), (m.V5 < m.ref - TOL).sum(),
             (m.V5 > m.ref + TOL).sum()))
    print("guard fired: %d rows ; V5 == V5u on %d"
          % (int(m["guard_MWKR"].sum()), (np.abs(m.V5 - m.V5u) <= TOL).sum()))
    g = m[m.obj.notna()]
    print("MILP better than V5u: %d ; V5u better: %d ; tie: %d"
          % ((g.obj < g.V5u - MILP_TOL).sum(), (g.obj > g.V5u + MILP_TOL).sum(),
             (np.abs(g.obj - g.V5u) <= MILP_TOL).sum()))
    print("SA+retr better than V5u: %d ; worse: %d ; tie: %d"
          % ((g.cmax_sar < g.V5u - TOL).sum(), (g.cmax_sar > g.V5u + TOL).sum(),
             (np.abs(g.cmax_sar - g.V5u) <= TOL).sum()))
    print("V5u at LB: %d ; SA+retr at LB: %d ; MILP at LB: %d"
          % ((np.abs(g.V5u - g.lb) < 1e-6).sum(), (np.abs(g.cmax_sar - g.lb) < 1e-6).sum(),
             (np.abs(g.obj - g.lb) < 1e-6).sum()))
    print("obj == des (warm start kept): r1 %d r2 %d ; obj improved: r1 %d r2 %d"
          % ((np.abs(g.obj_r1 - g.ref) <= MILP_TOL).sum(), (np.abs(g.obj_r2 - g.ref) <= MILP_TOL).sum(),
             (g.obj_r1 < g.ref - MILP_TOL).sum(), (g.obj_r2 < g.ref - MILP_TOL).sum()))


if __name__ == "__main__":
    main()
