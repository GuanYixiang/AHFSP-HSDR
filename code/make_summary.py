# -*- coding: utf-8 -*-
"""Build the three result tables from whatever the run has produced so far.

    summary/T1_gate_curve.md   the reserve-gate response curve (one row per R)
    summary/T2_search.md       MWKR+retr vs IG (and SA, if its csv is present)
    summary/T3_neh.md          MWKR+retr vs the NEH-style constructive priority
    summary/summary.md         the three tables in one file

Safe to run while the experiments are still running (partial data is fine) and
safe to run several times (it only reads the csv files).

    python make_summary.py                 # after run_all.py
    python make_summary.py --prefix smoke_ # matching a smoke run
"""
import argparse
import os

import numpy as np
import pandas as pd


def md(df, floatfmt="%.3f"):
    def fmt(v):
        if isinstance(v, float):
            return floatfmt % v
        return str(v)
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(fmt(v) for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def read(path):
    if not os.path.exists(path):
        return None
    try:
        d = pd.read_csv(path, encoding="utf-8-sig")
    except Exception as e:                                    # noqa: BLE001
        print("  ! cannot read %s: %s" % (path, e))
        return None
    if len(d) == 0:
        return None
    return d


def gate_table(d):
    d = d.copy()
    d["Rnum"] = pd.to_numeric(d["R"], errors="coerce")
    d.loc[d["R"].astype(str).str.upper() == "INF", "Rnum"] = np.inf
    d["g"] = (d["cmax_base"] - d["cmax"]) / d["cmax_base"] * 100.0
    d["gr"] = (d["cmax_base"] - d["cmax_gate"]) / d["cmax_base"] * 100.0
    d["ss"] = pd.to_numeric(d["store_share"], errors="coerce")
    g = d.groupby(["R", "Rnum"], as_index=False).agg(
        n=("g", "size"),
        gain_guarded=("g", "mean"),
        gain_raw=("gr", "mean"),
        store_share=("ss", "mean"),
        n_gate=("n_gate", "mean"),
        guard_used=("guard_used", "mean"))
    g = g.sort_values("Rnum").drop(columns=["Rnum"])
    g["store_share"] = g["store_share"] * 100.0
    g["guard_used"] = g["guard_used"] * 100.0
    g = g.rename(columns={"gate": "R", "store_share": "store_%",
                          "guard_used": "guard_%"})
    return g.round(3), d


def oracle_row(d):
    """per-instance best over the whole grid vs the never-store gate."""
    p = d.pivot_table(index=["point", "seed"], columns="R", values="cmax",
                      aggfunc="first")
    if "INF" not in p.columns:
        return None
    base = d.groupby(["point", "seed"])["cmax_base"].first()
    g_inf = ((base - p["INF"]) / base * 100.0)
    best = p.min(axis=1)
    g_or = ((base - best) / base * 100.0)
    out = pd.DataFrame([
        dict(strategy="fixed R=INF (never store)", n=len(g_inf),
             gain_pp=g_inf.mean()),
        dict(strategy="oracle over the grid", n=len(g_or), gain_pp=g_or.mean()),
        dict(strategy="gain of oracle over INF", n=len(g_or),
             gain_pp=(g_or - g_inf).mean())])
    return out.round(3)


def paired(d, col, base_col="cmax_mwkr"):
    g = (d[base_col] - d[col]) / d[base_col] * 100.0
    return g


def method_row(name, d, col):
    g = paired(d, col)
    return dict(method=name, n=len(g), gain_pp=g.mean(), median_pp=g.median(),
                p10_pp=g.quantile(.10), p90_pp=g.quantile(.90),
                win=int((d[col] < d["cmax_mwkr"] - 1e-9).sum()),
                tie=int((abs(d[col] - d["cmax_mwkr"]) <= 1e-9).sum()),
                loss=int((d[col] > d["cmax_mwkr"] + 1e-9).sum()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--sa", default="results_sa_budget_retr.csv")
    ap.add_argument("--out", default="summary")
    a = ap.parse_args(argv)
    P = lambda f: os.path.join(a.dir, a.prefix + f)           # noqa: E731
    out = os.path.join(a.dir, a.out)
    os.makedirs(out, exist_ok=True)

    blocks = []

    # ---------------------------------------------------------------- T1
    gg = read(P("results_gate_grid.csv"))
    if gg is not None:
        tab, d = gate_table(gg)
        blocks.append(("T1_gate_curve", "储备门控响应曲线（cmax 为守卫后）",
                       tab))
        orc = oracle_row(d)
        if orc is not None:
            blocks.append(("T1b_oracle", "加密网格上的 oracle 上限", orc))
    else:
        print("  - no results_gate_grid.csv yet")

    # ---------------------------------------------------------------- T2
    ig = read(P("results_ig_retr.csv"))
    sa = read(os.path.join(a.dir, a.sa)) if a.sa else None
    if ig is not None:
        rows = [method_row("MWKR + retrieve-first (start)", ig, "cmax_start"),
                method_row("IG (insertion search)", ig, "cmax_ig")]
        if sa is not None:
            m = ig.merge(sa[["point", "seed", "cmax_sa"]], on=["point", "seed"],
                         how="inner")
            if len(m):
                rows.append(method_row("SA + retrieve-first (same budget)",
                                       m, "cmax_sa"))
                d = (paired(m, "cmax_ig") - paired(m, "cmax_sa"))
                rows.append(dict(method="IG - SA (paired)", n=len(d),
                                 gain_pp=d.mean(), median_pp=d.median(),
                                 p10_pp=d.quantile(.10), p90_pp=d.quantile(.90),
                                 win=int((d > 1e-9).sum()),
                                 tie=int((abs(d) <= 1e-9).sum()),
                                 loss=int((d < -1e-9).sum())))
        t2 = pd.DataFrame(rows).round(3)
        t2 = t2.rename(columns={"gain_pp": "gain_%", "median_pp": "median_%",
                                "p10_pp": "p10_%", "p90_pp": "p90_%"})
        blocks.append(("T2_search", "搜索基线：同预算下的 IG vs SA", t2))
    else:
        print("  - no results_ig_retr.csv yet")

    # ---------------------------------------------------------------- T3
    nh = read(P("results_neh.csv"))
    if nh is not None:
        rows = [method_row("NEH (retrieve-first gate)", nh, "cmax_neh_retr"),
                method_row("NEH (official gate)", nh, "cmax_neh_thresh")]
        if gg is not None and "R" in gg.columns:
            inf = gg.loc[gg["R"].astype(str).str.upper() == "INF",
                         ["point", "seed", "cmax"]].rename(
                             columns={"cmax": "cmax_inf"})
            m = nh.merge(inf, on=["point", "seed"], how="inner")
            if len(m):
                dlt = (m["cmax_neh_retr"] - m["cmax_inf"]) / m["cmax_inf"] * 100
                rows.append(dict(method="NEH+retr minus MWKR+retr (paired)",
                                 n=len(dlt), gain_pp=dlt.mean(),
                                 median_pp=dlt.median(),
                                 p10_pp=dlt.quantile(.10),
                                 p90_pp=dlt.quantile(.90),
                                 win=int((dlt < -1e-9).sum()),
                                 tie=int((abs(dlt) <= 1e-9).sum()),
                                 loss=int((dlt > 1e-9).sum())))
        t3 = pd.DataFrame(rows).round(3)
        t3 = t3.rename(columns={"gain_pp": "gain_%", "median_pp": "median_%",
                                "p10_pp": "p10_%", "p90_pp": "p90_%"})
        blocks.append(("T3_neh", "构造式基线：NEH 改编版（正数 = 比 MWKR 差）",
                       t3))
    else:
        print("  - no results_neh.csv yet")

    if not blocks:
        print("nothing to summarise yet (no result csv found)")
        return 1

    for name, title, tab in blocks:
        p = os.path.join(out, name + ".md")
        with open(p, "w", encoding="utf-8") as f:
            f.write("## %s\n\n%s\n" % (title, md(tab)))
        tab.to_csv(os.path.join(out, name + ".csv"), index=False,
                   encoding="utf-8-sig")
        print("wrote", p)

    p = os.path.join(out, "summary.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write("# 补充实验结果汇总\n\n")
        for name, title, tab in blocks:
            f.write("## %s  (%s)\n\n%s\n\n" % (title, name, md(tab)))
    print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
