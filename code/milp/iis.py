# -*- coding: utf-8 -*-
"""Name the constraints that reject the DES starting point (needs Gurobi).

    python iis.py instances_all/S1-05__....json

Builds the model with the 2026-11-29a patch, applies the DES starting point as
variable bounds, and asks Gurobi for an irreducible infeasible subsystem (IIS).
It prints the *names* of the conflicting rows, which carry the equation numbers
of the model document, so the offending constraint is identified exactly.

Runtime: seconds.  Use it on the instances where run_batch reports
``phase1=NO_SOL_...`` or ``START_ERROR``.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import milp_v2 as M                                     # noqa: E402
import milp_start                                       # noqa: E402


def main(argv):
    path = argv[1]
    o = json.load(open(path, encoding="utf-8"))
    inst = M.inst_from_json(o)
    sp, maps = M.build(inst, lb_rows=True)
    fix, des, meta = milp_start.start_fix(inst, sp, maps)
    print("instance %s  N=%d B=%d kappa=%d K=%d m=%d nf=%d"
          % (os.path.basename(path)[:44], len(inst.pieces()), inst.B, inst.U,
             inst.K, inst.m, inst.nf))
    print("DES Cmax %.1f, %d variables fixed" % (des, len(fix)))

    import gurobipy as gp
    from gurobipy import GRB
    nv = len(sp.names)
    m = gp.Model("ahfsp")
    m.Params.OutputFlag = 0
    vtype = []
    for i in range(nv):
        if not sp.isint[i]:
            vtype.append(GRB.CONTINUOUS)
        elif sp.ub[i] <= 1.0 + 1e-9:
            vtype.append(GRB.BINARY)
        else:
            vtype.append(GRB.INTEGER)
    x = m.addVars(nv, lb=sp.lb, ub=sp.ub, vtype=vtype, name="v")
    for i in range(nv):
        x[i].VarName = sp.names[i]
    for coefs, lo, hi, nm in sp.rows:
        expr = gp.quicksum(c * x[k] for k, c in coefs.items())
        if lo == hi:
            m.addConstr(expr == lo, name=nm)
        elif hi == M.INF:
            m.addConstr(expr >= lo, name=nm)
        elif lo == -M.INF:
            m.addConstr(expr <= hi, name=nm)
        else:
            m.addConstr(expr >= lo, name=nm)
            m.addConstr(expr <= hi, name=nm + "_u")
    m.setObjective(0.0, GRB.MINIMIZE)

    idx = list(fix)
    vlist = [x[i] for i in range(nv)]
    m.setAttr("LB", [vlist[i] for i in idx], [float(fix[i]) for i in idx])
    m.setAttr("UB", [vlist[i] for i in idx], [float(fix[i]) for i in idx])

    t = time.time()
    m.optimize()
    print("status %d after %.1fs" % (m.Status, time.time() - t))
    if m.Status != GRB.INFEASIBLE:
        print("not infeasible -- nothing to explain")
        return 0
    m.computeIIS()
    names = [c.ConstrName for c in m.getConstrs() if c.IISConstr]
    print("\n%d conflicting constraints:" % len(names))
    for nm in names:
        print("   ", nm)
    try:
        lbs = [v.VarName for v in m.getVars() if v.IISLB]
        ubs = [v.VarName for v in m.getVars() if v.IISUB]
        if lbs or ubs:
            print("\nconflicting variable bounds: %d lower, %d upper"
                  % (len(lbs), len(ubs)))
            for nm in (lbs + ubs)[:20]:
                print("   ", nm)
    except Exception:                            # noqa: BLE001
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
