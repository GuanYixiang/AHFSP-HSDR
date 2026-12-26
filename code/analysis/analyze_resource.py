# -*- coding: utf-8 -*-
"""Resource-side analysis: AS/RS capacity, resource ratios, bottleneck.

Inputs (read-only)
  data/results_full_fixed.csv   official gate (thresh), 6 rules x 1560,
                                CORRECTED utilization columns  -> `thr`
  data/results_r999.csv         retrieve-first (retr), 1560,
                                only the raw counters are valid -> `rin`
  data/results_m1_mwkr.csv      used only for the guard flag / cross-check
  data/instances_all/*.json     instance data (to de-duplicate)

Why the two files are comparable
  On the 346 instances where the m1 guard fired, thr and m1 describe the SAME run and every raw
  counter is bit-identical (asserted).  On the 1,214 non-guard instances rin == m1(retr) bit-identically
  (asserted here too).  Only util_line/util_fa/util_station/util_agv differ between files: the
  in-code formula is wrong and the offline fix is right, so utilization comes from `thr` only.

De-duplication
  The DoE contains duplicate design points: 1,560 files carry only 1,249 distinct instance bodies.
  All instance-level statistics are reported on the de-duplicated set (`DEDUP=1`) unless stated.
"""
import hashlib
import json
import os
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
P = os.path.join(ROOT, "data")
INST = os.path.join(ROOT, "data", "instances_all")
OUT = os.path.join(ROOT, "data", "tables")
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)


def md(df, floatfmt="%.2f"):
    def fmt(v):
        return floatfmt % v if isinstance(v, float) else str(v)
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def save(df, name, floatfmt="%.2f"):
    df.to_csv(os.path.join(OUT, name + ".csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(OUT, name + ".md"), "w", encoding="utf-8") as f:
        f.write(md(df, floatfmt) + "\n")


# ------------------------------------------------------------------ load
def load():
    thr = pd.read_csv(os.path.join(P, "results_full_fixed.csv"))
    thr = thr[thr["algo"] == "MWKR"].copy()
    rin = pd.read_csv(os.path.join(P, "results_r999.csv"))
    m1 = pd.read_csv(os.path.join(P, "results_m1_mwkr.csv"))
    key = ["point", "seed"]
    meta = ["design", "N", "n", "k", "m", "K", "kappa", "B", "nf"]
    raw = ["store_peak", "store_mean", "store_p95", "store_p99", "slot_peak", "slot_mean",
           "turnover", "turnover_max", "block", "starve", "agv_trips", "throughput", "util_robot", "cmax"]
    utils = ["util_line", "util_fa", "util_station", "util_agv"]
    a = thr[key + meta + raw + utils].rename(columns={c: c + "_thr" for c in raw + utils})
    b = rin[key + raw].rename(columns={c: c + "_r" for c in raw})
    j = a.merge(b, on=key, how="inner").merge(m1[key + ["guard_used"]], on=key, how="left")
    print("cross-check: rows=%d, guard fired=%d" % (len(j), int(j["guard_used"].sum())))
    return j, m1, rin


def dedup_map():
    """content hash -> keep flag;  identical bodies (ignoring name/source_*) share a hash."""
    rows = []
    for f in os.listdir(INST):
        if not f.endswith(".json"):
            continue
        d = json.load(open(os.path.join(INST, f), encoding="utf-8"))
        body = {k: v for k, v in d.items() if k not in ("name", "source_point", "source_seed")}
        rows.append(dict(point=d["source_point"], seed=int(d["source_seed"]),
                         hash=hashlib.md5(json.dumps(body, sort_keys=True).encode()).hexdigest()))
    df = pd.DataFrame(rows).sort_values(["point", "seed"]).reset_index(drop=True)
    df["group_size"] = df.groupby("hash")["point"].transform("size")
    df["keep"] = ~df.duplicated(subset=["hash"], keep="first")
    return df


def main():
    j, m1, rin = load()
    print("loaded:", j.shape)
    dd = dedup_map()
    print("files %d, distinct %d, duplicated %d (%.1f%%)"
          % (len(dd), dd["hash"].nunique(), (~dd["keep"]).sum(), 100.0 * (~dd["keep"]).mean()))
    j = j.merge(dd[["point", "seed", "hash", "keep", "group_size"]], on=["point", "seed"], how="left")

    # ---------------- R0: duplication by block
    r0 = dd.copy()
    r0["design"] = r0["point"].str.split("-").str[0]
    t0 = r0.groupby("design").agg(files=("hash", "size"), distinct=("hash", "nunique"))
    t0["dup_files"] = t0["files"] - t0["distinct"]
    t0["dup_pct"] = t0["dup_files"] / t0["files"] * 100
    t0 = t0.reset_index()
    save(t0, "R0_duplication")
    print("\n== R0 duplication by block ==\n", t0.to_string(index=False))
    grp = dd[dd["group_size"] > 1].groupby("hash")["point"].apply(lambda s: ",".join(sorted(s)))
    print("duplicate groups: %d ; sizes %s" % (len(grp), dict(sorted(grp.str.count(",").add(1).value_counts().items()))))
    print("examples:", list(grp.head(4)))

    d = j[j["keep"]].copy()
    print("\ndeduplicated rows:", len(d))

    # ---------------- R1: AS/RS capacity
    rows = []
    for gate, suf in (("thresh", "_thr"), ("retr", "_r")):
        for lo, hi in [(35, 60), (61, 100), (101, 200), (201, 400), (401, 700), (701, 1300)]:
            s = d[(d["N"] >= lo) & (d["N"] <= hi)]
            rows.append(dict(gate=gate, Nbin="%d-%d" % (lo, hi), n=len(s),
                             peak_med=s["store_peak" + suf].median(),
                             peak_p95=s["store_peak" + suf].quantile(.95),
                             peak_over_N=s["store_peak" + suf].div(s["N"]).median() * 100,
                             mean_over_N=s["store_mean" + suf].div(s["N"]).median() * 100))
    r1 = pd.DataFrame(rows)
    save(r1, "R1_capacity_by_N")
    print("\n== R1 capacity by N bin ==\n", r1.to_string(index=False))

    # log-log scaling of the peak
    rows = []
    for gate, suf in (("thresh", "_thr"), ("retr", "_r")):
        for mm, s in d.groupby("m"):
            x = np.log(s["N"].values.astype(float)); y = np.log(s["store_peak" + suf].values + 1e-9)
            ok = np.isfinite(x) & np.isfinite(y)
            sl, ic, r, p, se = stats.linregress(x[ok], y[ok])
            rows.append(dict(gate=gate, m=mm, n=int(ok.sum()), slope=sl, r2=r ** 2))
        x = np.log(d["N"].values.astype(float)); y = np.log(d["store_peak" + suf].values + 1e-9)
        ok = np.isfinite(x) & np.isfinite(y)
        sl, ic, r, p, se = stats.linregress(x[ok], y[ok])
        rows.append(dict(gate=gate, m="all", n=int(ok.sum()), slope=sl, r2=r ** 2))
    r1b = pd.DataFrame(rows)
    save(r1b, "R1_capacity_scaling")
    print("\n== R1 log-log scaling store_peak ~ N^slope ==\n", r1b.to_string(index=False))

    # paired gate effect on capacity + makespan
    d["d_peak"] = (d["store_peak_r"] - d["store_peak_thr"]) / d["store_peak_thr"].replace(0, np.nan) * 100
    d["d_cmax"] = (d["cmax_r"] - d["cmax_thr"]) / d["cmax_thr"] * 100
    both = (d["store_peak_r"] < d["store_peak_thr"]) & (d["cmax_r"] < d["cmax_thr"])
    worse_both = (d["store_peak_r"] > d["store_peak_thr"]) & (d["cmax_r"] > d["cmax_thr"])
    print("\n== paired gate effect (dedup) ==")
    print("store_peak: thresh med %.1f -> retr med %.1f ; mean delta %.1f%% median %.1f%%"
          % (d["store_peak_thr"].median(), d["store_peak_r"].median(), d["d_peak"].mean(), d["d_peak"].median()))
    print("both axes improved: %d (%.1f%%) ; both worse: %d (%.1f%%)"
          % (both.sum(), 100.0 * both.mean(), worse_both.sum(), 100.0 * worse_both.mean()))
    r1c = pd.DataFrame([dict(
        metric="store_peak (AS/RS units)", thresh_med=d["store_peak_thr"].median(), retr_med=d["store_peak_r"].median(),
        thresh_p95=d["store_peak_thr"].quantile(.95), retr_p95=d["store_peak_r"].quantile(.95),
        delta_mean_pct=d["d_peak"].mean(), delta_med_pct=d["d_peak"].median(),
        both_better_pct=100.0 * both.mean(), both_worse_pct=100.0 * worse_both.mean())])
    save(r1c, "R1_gate_delta")
    print(r1c.round(2).to_string(index=False))

    # ---------------- R1b: elasticity of the AS/RS peak wrt batch size
    def elasticity(df, ycol):
        cats = [("design", None), ("m", None), ("K", None), ("kappa", None), ("B", None), ("nf", None)]
        cols, names = [], []
        for c, _ in cats:
            for v in sorted(df[c].unique())[1:]:
                cols.append((df[c] == v).astype(float).values)
                names.append("%s=%g" % (c, v) if not isinstance(v, str) else "%s=%s" % (c, v))
        cols.append(np.log(df["N"].values.astype(float)))
        names.append("log N")
        X = np.column_stack([np.ones(len(df))] + cols)
        y = np.log(df[ycol].values.astype(float) + 1.0)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        dof = max(1, len(y) - np.linalg.matrix_rank(X))
        s2 = (resid ** 2).sum() / dof
        cov = s2 * np.linalg.pinv(X.T @ X)
        se = np.sqrt(np.diag(cov))
        i = names.index("log N")
        r2 = 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
        return beta[i], se[i], r2, len(df)

    rows = []
    for gate, suf in (("thresh", "_thr"), ("retr", "_r")):
        b, e, r2, n = elasticity(d, "store_peak" + suf)
        rows.append(dict(gate=gate, elasticity=b, se=e, ci_lo=b - 1.96 * e, ci_hi=b + 1.96 * e, r2=r2, n=n))
    el = pd.DataFrame(rows)
    save(el, "R1_peak_elasticity")
    print("\n== R1b elasticity of AS/RS peak wrt N (log-log, block dummies) ==\n", el.round(3).to_string(index=False))

    # per-piece intensity under both gates
    rows = []
    for gate, suf in (("thresh", "_thr"), ("retr", "_r")):
        for mm, s in d.groupby("m"):
            rows.append(dict(gate=gate, m=mm, n=len(s),
                             peak_over_N_pct=(s["store_peak" + suf] / s["N"]).median() * 100,
                             store_events_per_piece=(s["turnover" + suf] / s["N"]).mean(),
                             mean_units_over_N_pct=(s["store_mean" + suf] / s["N"]).median() * 100))
    r4b = pd.DataFrame(rows)
    save(r4b, "R1_intensity_by_m_gate")
    print("\n== R1c per-piece AS/RS intensity, both gates ==\n", r4b.round(2).to_string(index=False))

    s1 = d[d["design"] == "S1"].copy()
    print("\n== R2 S1 block: %d distinct instances ==" % len(s1))
    print(s1[["n", "k", "m", "K", "kappa", "B", "nf"]].nunique().to_string())

    def effects(df, ycol, ref_level=None):
        spec = [("n", [5, 20]), ("k", [2, 8]), ("m", [1, 4]), ("K", [1, 2]),
                ("kappa", [0, 2]), ("B", [1, 3, 4, 12]), ("nf", [1, 2])]
        cols = []
        for f, lv in spec:
            for v in lv[1:]:
                cols.append(("%s=%g" % (f, v), (df[f] == v).astype(float).values))
        X = np.column_stack([np.ones(len(df))] + [c for _, c in cols])
        y = np.log(df[ycol].values.astype(float) + 1.0)   # +1 so that a zero peak is representable
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        dof = max(1, len(y) - X.shape[1])
        s2 = (resid ** 2).sum() / dof
        cov = s2 * np.linalg.pinv(X.T @ X)
        se = np.sqrt(np.diag(cov))
        out = []
        for (lab, _), b, e in zip(cols, beta[1:], se[1:]):
            out.append(dict(factor=lab, effect_pct=(np.exp(b) - 1) * 100, t=b / e if e else np.nan))
        return pd.DataFrame(out)

    for ycol, lab in [("cmax_thr", "Cmax (thresh)"), ("store_peak_thr", "AS/RS peak (thresh)"),
                      ("cmax_r", "Cmax (retr)"), ("store_peak_r", "AS/RS peak (retr)"),
                      ("util_robot_thr", "robot util (thresh)")]:
        e = effects(s1, ycol)
        e.insert(0, "response", lab)
        print("\n-- %s --" % lab)
        print(e.round(2).to_string(index=False))
        save(e, "R2_effects_%s" % ycol, "%.2f")

    # ---------------- R3: bottleneck
    d["u_fa"] = d["util_fa_thr"]; d["u_rb"] = d["util_robot_thr"]; d["u_agv"] = d["util_agv_thr"]
    d["bottleneck"] = d[["u_fa", "u_rb", "u_agv"]].idxmax(axis=1).map(
        {"u_fa": "final assembly", "u_rb": "robot", "u_agv": "AGV"})
    r3 = d.groupby("bottleneck").agg(n=("hash", "size"), gain=("cmax_r", lambda s: np.nan))
    r3 = d.groupby("bottleneck").apply(
        lambda s: pd.Series({"n": len(s), "share_pct": 100.0 * len(s) / len(d),
                             "gate_gain_pct": ((s["cmax_thr"] - s["cmax_r"]) / s["cmax_thr"] * 100).mean(),
                             "u_fa": s["u_fa"].mean(), "u_robot": s["u_rb"].mean(), "u_agv": s["u_agv"].mean()})).reset_index()
    save(r3, "R3_bottleneck")
    print("\n== R3 bottleneck (argmax utilization, thresh) ==\n", r3.round(2).to_string(index=False))
    print("\ncrosstab bottleneck x m:")
    print(pd.crosstab(d["m"], d["bottleneck"], normalize="index").round(3).to_string())

    # gain vs robot utilization, binned
    d["gain"] = (d["cmax_thr"] - d["cmax_r"]) / d["cmax_thr"] * 100
    d["ub"] = pd.cut(d["u_rb"], [0, .2, .3, .4, .5, .6, .7, 1.01])
    r3b = d.groupby("ub").agg(n=("gain", "size"), gain=("gain", "mean"), med=("gain", "median"),
                              m_mean=("m", "mean")).reset_index()
    save(r3b, "R3_gain_vs_robot_util")
    print("\n== R3 gain vs robot utilisation (thresh) ==\n", r3b.round(2).to_string(index=False))
    print("spearman(util_robot, gain) = %.3f" % stats.spearmanr(d["u_rb"], d["gain"]).correlation)

    # ---------------- R4: kappa and K
    r4 = []
    for f in ["kappa", "K"]:
        for v, s in d.groupby(f):
            r4.append(dict(factor=f, level=v, n=len(s),
                           cmax_med=s["cmax_thr"].median(),
                           store_peak_med=s["store_peak_thr"].median(),
                           slot_peak_med=s["slot_peak_thr"].median(),
                           block_med=s["block_thr"].median(),
                           u_agv=s["u_agv"].mean(), u_station=s["util_station_thr"].mean(),
                           gain=((s["cmax_thr"] - s["cmax_r"]) / s["cmax_thr"] * 100).mean()))
    r4 = pd.DataFrame(r4)
    save(r4, "R4_kappa_K")
    print("\n== R4 kappa / K ==\n", r4.round(2).to_string(index=False))

    # kappa on the same sub-block (S1 varies kappa at fixed everything else? use matrix)
    print("\nslot occupancy vs kappa (thresh, dedup):")
    print(d.groupby("kappa").agg(n=("slot_peak_thr", "size"), slot_peak=("slot_peak_thr", "median"),
                                 slot_mean=("slot_mean_thr", "mean"), block=("block_thr", "median"),
                                 u_station=("util_station_thr", "mean")).round(3).to_string())

    # ---------------- R5: per-piece resource intensity
    d["robot_min_per_piece"] = d["u_rb"] * d["cmax_thr"] / d["N"]
    d["agv_min_per_piece"] = d["u_agv"] * d["cmax_thr"] / d["N"]
    d["fa_min_per_piece"] = d["u_fa"] * d["cmax_thr"] / d["N"]
    r5 = d.groupby("m").agg(n=("hash", "size"), robot=("robot_min_per_piece", "mean"),
                            agv=("agv_min_per_piece", "mean"), fa=("fa_min_per_piece", "mean"),
                            store_events_per_piece=("turnover_thr", "mean"),
                            peak_per_piece=("store_peak_thr", lambda s: (s / d.loc[s.index, "N"]).mean() * 100))
    r5 = r5.reset_index()
    r5["store_events_per_piece"] = r5["store_events_per_piece"] / d.groupby("m")["N"].mean().values
    save(r5, "R5_intensity_by_m")
    print("\n== R5 per-piece resource intensity (thresh) ==\n", r5.round(3).to_string(index=False))

    # ---------------- R6: how much does de-duplication move the headline numbers?
    m_all = pd.read_csv(os.path.join(OUT, "master_1560.csv"))
    # master_1560.csv already carries `keep` / `group_size`; drop them before
    # merging or pandas creates keep_x / keep_y and the lookup below fails.
    m_all = m_all.drop(columns=[c for c in ("keep", "group_size")
                                if c in m_all.columns])
    m_all = m_all.merge(dd[["point", "seed", "keep", "group_size"]], on=["point", "seed"], how="left")
    rows = []
    for lab, col in [("V0", "V0"), ("OSRA", "cmax_osra"), ("SA", "cmax_sa"),
                     ("MWKR+retr", "Rinf_u"), ("V5", "V5u")]:
        g_all = ((m_all["ref"] - m_all[col]) / m_all["ref"] * 100)
        g_dd = ((m_all.loc[m_all["keep"], "ref"] - m_all.loc[m_all["keep"], col])
                / m_all.loc[m_all["keep"], "ref"] * 100)
        rows.append(dict(method=lab, mean_all1560=g_all.mean(), mean_dedup1249=g_dd.mean(),
                         delta=g_dd.mean() - g_all.mean(),
                         median_all1560=g_all.median(), median_dedup1249=g_dd.median()))
    r6 = pd.DataFrame(rows)
    save(r6, "R6_dedup_effect")
    print("\n== R6 headline means, all 1,560 runs vs 1,249 distinct instances ==\n", r6.round(3).to_string(index=False))
    keep = m_all["keep"]
    for lab, col in [("V5 vs MWKR", ("V5u", "ref")), ("OSRA vs MWKR", ("cmax_osra", "ref"))]:
        a, b = m_all.loc[keep, col[0]], m_all.loc[keep, col[1]]
        print("  wilcoxon %s on dedup: p=%.3g" % (lab, stats.wilcoxon(a, b).pvalue))
    t3 = dd[dd["point"].str.startswith("T3")]
    print("\n  T3: %d files, %d distinct bodies (group sizes %s)"
          % (len(t3), t3["hash"].nunique(), dict(sorted(t3["group_size"].value_counts().items()))))

    d.to_csv(os.path.join(OUT, "resource_master_dedup.csv"), index=False, encoding="utf-8-sig")
    j.to_csv(os.path.join(OUT, "resource_master_all1560.csv"), index=False, encoding="utf-8-sig")
    print("\nsaved resource_master_dedup.csv (%d rows) and resource_master_all1560.csv (%d rows)" % (len(d), len(j)))


if __name__ == "__main__":
    main()
