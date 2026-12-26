# -*- coding: utf-8 -*-
"""Supplementary experiment 4: the rule-selection "decision ladder" (no DES).

Question it answers: can a learned selector recover the 6-rule oracle gain
(0.499 pp over MWKR) while spending 1 DES instead of 6?

The ladder is deliberately ordered from dumb to smart, because the scientific
claim is about *learnability at a cost*, not about which classifier is best:

    1. constant MWKR                       (0 DES of selection)
    2. cell lookup  m / K / kappa / mK / mKk   (a table, not a model)
    3. ridge per rule  (predict each rule's gain, take argmax)
    4. ridge + margin  (switch only if the predicted edge exceeds delta)
    5. multinomial logistic                (the textbook baseline)
    --   oracle (best of 6, 6 DES)          <- ceiling
    --   V5u = the 6-DES portfolio           <- what a selector must match

All models are fit under leave-one-design-block-out CV (9 folds), the same
protocol used for the gate-threshold CV, so the numbers are out-of-sample.

Run (no DES needed):
    python selector_ladder.py
Writes data/tables/selector_ladder_design.md (design factors only) and
data/tables/selector_ladder_full.md (plus a-priori instance structure).
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MASTER = os.path.join(ROOT, "data", "tables", "master_1560.csv")
POINTS = os.path.join(ROOT, "data", "design_points.csv")
INST = os.path.join(ROOT, "data", "instances_all")
RULES = ["MWKR", "SPT", "LPT", "FCFS", "DEADLINE", "RND"]


def instance_features():
    """a-priori structure of each instance (known before solving, no traces)."""
    import json
    man = pd.read_csv(os.path.join(INST, "manifest.csv"))
    rows = []
    for r in man.itertuples(index=False):
        d = json.load(open(os.path.join(INST, r.instance + ".json"),
                           encoding="utf-8"))
        tS = np.asarray([x for row in d["tS"] for x in row], float)
        tF = np.asarray([x for o in d["tF"] for row in o for x in row], float)
        tA = np.asarray([x for row in d["tA"] for x in row], float)
        dvec = np.asarray([x for row in d["d"] for x in row], float)
        rows.append(dict(point=r.point, seed=int(r.seed),
                         f_tS_mean=tS.mean(), f_tS_cv=tS.std() / (tS.mean() + 1e-9),
                         f_tS_max=tS.max(),
                         f_tF_mean=tF.mean(), f_tF_cv=tF.std() / (tF.mean() + 1e-9),
                         f_tA_mean=tA.mean(), f_tA_cv=tA.std() / (tA.mean() + 1e-9),
                         f_d_mean=dvec.mean(), f_d_max=dvec.max(),
                         f_d_sum=dvec.sum()))
    return pd.DataFrame(rows)


def load(with_json=True):
    m = pd.read_csv(MASTER)
    dp = pd.read_csv(POINTS, encoding="utf-8-sig")
    dp.columns = ["block", "point", "n", "k", "m", "K", "kappa", "br", "nf",
                  "dist", "mix", "tL", "tU", "rho", "group", "alpha"]
    m = m.merge(dp[["point", "dist", "mix", "br", "alpha"]], on="point",
                how="left")
    assert m["dist"].notna().all()
    if with_json:
        m = m.merge(instance_features(), on=["point", "seed"], how="left")
        assert m["f_tS_mean"].notna().all(), "instance features did not merge"
    return m


def design_matrix(m, with_json=True):
    """numeric features: design factors + log size (+ a-priori instance structure)."""
    X = pd.DataFrame(index=m.index)
    X["logN"] = np.log(m["N"].astype(float))
    X["logn"] = np.log(m["n"].astype(float))
    X["k"] = m["k"].astype(float)
    X["m"] = m["m"].astype(float)
    X["K"] = m["K"].astype(float)
    X["kappa"] = m["kappa"].astype(float)
    X["B"] = m["B"].astype(float)
    X["nf"] = m["nf"].astype(float)
    X["br"] = m["br"].astype(float)
    X["mix"] = m["mix"].astype(float)
    X["alpha"] = m["alpha"].astype(float)
    X["dist_U"] = (m["dist"] == "U").astype(float)
    X["dist_D"] = (m["dist"] == "D").astype(float)
    X["dist_M"] = (m["dist"] == "M").astype(float)
    if with_json:
        for c in [c for c in m.columns if c.startswith("f_")]:
            X[c] = m[c].astype(float)
    return X


def gains(m):
    mw = m["gate_MWKR"].to_numpy(float)
    Y = np.column_stack([(mw - m["gate_" + r].to_numpy(float)) / mw * 100.0
                         for r in RULES])
    C = np.column_stack([m["gate_" + r].to_numpy(float) for r in RULES])
    return Y, C, mw


def cv_folds(m):
    return list(m.groupby("design").groups.items())


def fit_ridge(X, y, lam=1.0):
    Xb = np.column_stack([np.ones(len(X)), X])
    A = Xb.T @ Xb + lam * np.eye(Xb.shape[1])
    A[0, 0] -= lam                      # do not penalise the intercept
    return np.linalg.solve(A, Xb.T @ y)


def pred_ridge(beta, X):
    return np.column_stack([np.ones(len(X)), X]) @ beta


def fit_softmax(X, lab, n_class=6, iters=600, lr=0.35, lam=1e-2):
    Xb = np.column_stack([np.ones(len(X)), X])
    W = np.zeros((Xb.shape[1], n_class))
    Y = np.eye(n_class)[lab]
    n = len(Xb)
    for _ in range(iters):
        Z = Xb @ W
        Z -= Z.max(axis=1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(axis=1, keepdims=True)
        G = Xb.T @ (P - Y) / n + lam * W
        W -= lr * G
    return W


def main(m, Xs, Y, mw, best, blocks):
    rows = []

    def add(name, chosen_gain, cost, note=""):
        g = float(chosen_gain.mean())
        rows.append(dict(strategy=name, gain_pp=g, oracle_pct=100.0 * g / best.mean(),
                         cost_des=cost, note=note))

    add("constant MWKR", np.zeros(len(m)), 1, "no selection at all")
    add("oracle (best of 6)", best, 6, "ceiling, needs hindsight")

    # ---- cell lookups
    for cols in (["m"], ["K"], ["kappa"], ["m", "K"], ["m", "K", "kappa"]):
        key = m[cols].astype(str).agg("|".join, axis=1)
        chosen = np.zeros(len(m))
        for b, te_idx in blocks:
            tr = ~m.index.isin(te_idx)
            tab = pd.DataFrame(Y[tr], index=m.index[tr]).groupby(key[tr]).mean()
            cnt = key[tr].value_counts()
            for i in te_idx:
                k = key[i]
                r = int(tab.loc[k].to_numpy().argmax()) if (
                    k in tab.index and cnt.get(k, 0) >= 8) else 0
                chosen[i] = Y[i, r]
        add("cell lookup (%s)" % ",".join(cols), chosen, 1, "table, LOO by block")

    # ---- ridge per rule, argmax
    for lam in (1.0, 10.0):
        chosen = np.zeros(len(m))
        for b, te_idx in blocks:
            tr = ~m.index.isin(te_idx)
            P = np.column_stack([pred_ridge(fit_ridge(Xs[tr], Y[tr, r], lam),
                                            Xs[te_idx]) for r in range(6)])
            r = P.argmax(axis=1)
            chosen[te_idx] = Y[np.asarray(te_idx), r]
        add("ridge per rule (lam=%g)" % lam, chosen, 1, "predict gain, take argmax")

    # ---- ridge + conservative margin
    for delta in (0.5, 1.0):
        chosen = np.zeros(len(m))
        for b, te_idx in blocks:
            tr = ~m.index.isin(te_idx)
            P = np.column_stack([pred_ridge(fit_ridge(Xs[tr], Y[tr, r], 1.0),
                                            Xs[te_idx]) for r in range(6)])
            r = P.argmax(axis=1)
            r = np.where(P.max(axis=1) - P[:, 0] > delta, r, 0)
            chosen[te_idx] = Y[np.asarray(te_idx), r]
        add("ridge + margin %.1f pp" % delta, chosen, 1, "default MWKR unless edge")

    # ---- multinomial logistic
    lab = Y.argmax(axis=1)
    chosen = np.zeros(len(m))
    for b, te_idx in blocks:
        tr = ~m.index.isin(te_idx)
        W = fit_softmax(Xs[tr], lab[tr])
        P = np.column_stack([np.ones(len(te_idx)), Xs[te_idx]]) @ W
        r = P.argmax(axis=1)
        chosen[te_idx] = Y[np.asarray(te_idx), r]
    add("multinomial logistic", chosen, 1, "6-class softmax, same features")

    # ---- reference: the 6-DES portfolio already in the paper
    g5 = (mw - m["V5u"].to_numpy(float)) / mw * 100.0
    add("V5u portfolio (6 DES)", g5, 6, "reference, not a selector")

    out = pd.DataFrame(rows).round(3)
    print(out.to_string(index=False))
    win = pd.Series(lab).value_counts(normalize=True).reindex(range(6),
                                                             fill_value=0)
    print("\nwinner share:", ", ".join("%s %.1f%%" % (RULES[i], 100 * win[i])
                                       for i in range(6)))

    # where does the oracle actually want to switch, and is that a signal?
    sw = (lab != 0)
    blk = pd.DataFrame({"design": m["design"].to_numpy(), "switch": sw,
                        "oracle_pp": best})
    tab = blk.groupby("design").agg(n=("switch", "size"),
                                    switch_share=("switch", "mean"),
                                    oracle_pp=("oracle_pp", "mean"))
    tab["switch_share"] = (100 * tab["switch_share"]).round(1)
    tab["oracle_pp"] = tab["oracle_pp"].round(3)
    print("\nper block:")
    print(tab.to_string())

    p = os.path.join(ROOT, "data", "tables", "selector_ladder_%s.md"
                     % ("full" if Xs.shape[1] > 16 else "design"))
    with open(p, "w", encoding="utf-8") as f:
        f.write("# rule-selection decision ladder (leave-one-block-out)\n\n")
        f.write("features: %d (design factors%s)\n\n"
                % (Xs.shape[1], " + a-priori instance structure"
                   if Xs.shape[1] > 16 else ""))
        f.write("| " + " | ".join(out.columns) + " |\n")
        f.write("|" + "---|" * len(out.columns) + "\n")
        for row in out.itertuples(index=False):
            f.write("| " + " | ".join(str(v) for v in row) + " |\n")
        f.write("\nwinner share: " + ", ".join(
            "%s %.1f%%" % (RULES[i], 100 * win[i]) for i in range(6)) + "\n")
        f.write("\n## per block\n\n| " + " | ".join(tab.reset_index().columns)
                + " |\n")
        f.write("|" + "---|" * len(tab.columns) + "\n")
        for row in tab.reset_index().itertuples(index=False):
            f.write("| " + " | ".join(str(v) for v in row) + " |\n")
    print("wrote", p)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-json", action="store_true",
                    help="design factors only (skip a-priori instance features)")
    a = ap.parse_args()
    with_json = not a.no_json
    m = load(with_json)
    X = design_matrix(m, with_json).to_numpy(float)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Xs = (X - mu) / sd
    Y, C, mw = gains(m)
    best = Y.max(axis=1)
    blocks = cv_folds(m)
    main(m, Xs, Y, mw, best, blocks)
