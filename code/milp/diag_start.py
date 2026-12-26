# -*- coding: utf-8 -*-
"""Why does the DES starting point fail on some instances?

    python diag_start.py [instance.json ...]        # default: the 16 sampled
    python diag_start.py --dir instances_all --max-N 200 --limit 200

No solver needed: it only builds the model to get the variable names, calls
milp_start.start_fix, and *tests the fixed ranks against the rank rows by hand*.
That tells us which row family the DES schedule contradicts, instead of the
solver just answering INFEASIBLE.

Rows that involve nothing but fixed quantities:

  (29a) p[b] > p[a]  =>  CS[b] >= CS[a]          (entry order = arrival order)
  (29b) q[b] > q[a]  =>  SL[b] >= SL[a]          (exit order  = departure order)
  (29c) e[a,b]=1     =>  p[a]-q[b] == B  and  CS[a] >= SL[b]
        start_fix sets e[a,b]=1 exactly when p[a]-q[b]==B, so the first part
        holds by construction and only the time row can break.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import milp_v2 as M                                     # noqa: E402
import milp_start                                       # noqa: E402

EPS = 1e-9


def check(path):
    with open(path, encoding="utf-8") as f:
        inst = M.inst_from_json(json.load(f))
    sp, maps = M.build(inst, lb_rows=True)
    fix, des, meta = milp_start.start_fix(inst, sp, maps)
    name2i = {nm: i for i, nm in enumerate(sp.names)}
    g = lambda nm: fix[name2i[nm]]                      # noqa: E731
    N = len(maps["P"])
    CS = [g("CS[%d]" % a) for a in range(N)]
    SL = [g("SL[%d]" % a) for a in range(N)]
    p = [g("p[%d]" % a) for a in range(N)]
    q = [g("q[%d]" % a) for a in range(N)]
    SS = [g("SS[%d]" % a) for a in range(N)]
    B = min(inst.B, N)

    v_a = [(a, b, p[b] - p[a], CS[b] - CS[a])
           for a in range(N) for b in range(N)
           if p[b] > p[a] and CS[b] < CS[a] - EPS]
    v_b = [(a, b, q[b] - q[a], SL[b] - SL[a])
           for a in range(N) for b in range(N)
           if q[b] > q[a] and SL[b] < SL[a] - EPS]
    v_c = []
    for a in range(N):
        for b in range(N):
            if a != b and p[a] - q[b] == B and CS[a] < SL[b] - EPS:
                v_c.append((a, b, p[a], q[b], CS[a], SL[b], SL[b] - CS[a]))
    v_30 = [(a, a + 1) for a in range(N - 1)
            if abs(SS[a + 1] - SS[a]) < EPS]   # only same-job pairs matter
    return dict(inst=inst, N=N, B=B, des=des, meta=meta, v_a=v_a, v_b=v_b,
                v_c=v_c, v_30=v_30, CS=CS, SL=SL, p=p, q=q, maps=maps,
                imp=impossible_rows(sp, fix))


def report(path, d):
    bad = d["v_a"] or d["v_b"] or d["v_c"] or d["imp"]
    tag = "BAD " if bad else "OK  "
    print("%s %-44s N=%3d B=%2d e=%2d  (29a)=%d (29b)=%d (29c)=%d"
          % (tag, os.path.basename(path)[:44], d["N"], d["B"],
             d["meta"]["e_pairs"], len(d["v_a"]), len(d["v_b"]), len(d["v_c"])),
          flush=True)
    for (a, b, dp, dt) in d["v_a"][:2]:
        print("     (29a) p[%d]=%d < p[%d]=%d but CS %.1f < CS %.1f  (slip %.1f)"
              % (a, d["p"][a], b, d["p"][b], d["CS"][a], d["CS"][b], -dt))
    for (a, b, p_a, q_b, cs, sl, slip) in d["v_c"][:3]:
        print("     (29c) e[%d,%d]=1: p=%d q=%d  but CS %.1f < SL %.1f  "
              "(slip %.1f)" % (a, b, p_a, q_b, cs, sl, slip))
    if d["v_c"]:
        print("     (29c) worst slip %.1f, %d/%d pairs"
              % (max(v[6] for v in d["v_c"]), len(d["v_c"]),
                 d["meta"]["e_pairs"]))
    imp = d["imp"]
    if imp:
        print("     %d row(s) impossible even with every free variable helping:"
              % len(imp))
        for (name, lo, hi, mn, mx) in imp[:6]:
            print("       %-28s [%g,%g] activity [%.1f,%.1f]"
                  % (name, lo, hi, mn, mx))


def impossible_rows(sp, fix):
    """Rows that cannot hold whatever the free variables do (with fix applied).

    After fixing, each row's feasible activity interval is [min_act, max_act]
    from the box of every variable.  If that interval misses the row bounds the
    row alone proves infeasibility -- and the presolve of any solver sees
    exactly this, which is why the INF is reported in seconds.
    """
    lb = list(sp.lb)
    ub = list(sp.ub)
    for i, v in fix.items():
        lb[i] = ub[i] = float(v)
    out = []
    for (c, lo, hi, name) in sp.rows:
        mn = 0.0
        mx = 0.0
        for i, w in c.items():
            if w > 0:
                mn += w * lb[i]
                mx += w * ub[i]
            else:
                mn += w * ub[i]
                mx += w * lb[i]
        if mx < lo - EPS or mn > hi + EPS:
            out.append((name, lo, hi, mn, mx))
    return out


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    if not args:
        man = os.path.join(HERE, "instances_all")
        want = ["S3-00__n20-k2-m1-K1-u2-B3-nf2-D-x1-s9",
                "S1-29__n20-k2-m4-K2-u2-B4-nf1-M-x1-s0",
                "S1-16__n5-k2-m1-K1-u2-B1-nf1-U-x1-s7",
                "S1-30__n5-k8-m4-K2-u2-B4-nf1-U-x2-s3",
                "S1-05__n20-k2-m4-K1-u0-B4-nf2-U-x2-s6",
                "S2-08__n5-k5-m2-K1-u1-B2-nf1-U-x1-s6",
                "S1-13__n20-k2-m4-K2-u0-B4-nf1-M-x1-s8",
                "S1-21__n20-k2-m4-K1-u2-B4-nf2-U-x2-s8"]
        args = [os.path.join(man, w + ".json") for w in want]
    bad = 0
    for p in args:
        if not os.path.exists(p):
            print("missing", p)
            continue
        d = check(p)
        report(p, d)
        bad += bool(d["v_a"] or d["v_b"] or d["v_c"] or d["imp"])
    print("%d bad of %d" % (bad, len(args)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
