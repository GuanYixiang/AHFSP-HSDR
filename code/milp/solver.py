# -*- coding: utf-8 -*-
"""Backend-neutral solve helpers: Gurobi when present, HiGHS otherwise.

The batch itself only ever calls milp_v2.solve_gurobi, but the diagnostic
scripts (selftest, sample_warm) also need LP relaxations and "solve with these
variables fixed".  On the server only Gurobi is installed, so everything here
goes through the same two entry points in milp_v2 and picks whichever backend
can actually be imported.

`probe()` returns the backend *and* the import errors, so a missing backend
reports which interpreter is running and why each import failed instead of a
bare "?".
"""
import sys

import milp_v2 as M

_CACHE = {}


def probe():
    """('gurobi'|'highs'|'?', [note, ...])"""
    if "r" in _CACHE:
        return _CACHE["r"]
    notes = []
    for mod, name in (("gurobipy", "gurobi"), ("highspy", "highs")):
        try:
            __import__(mod)
            _CACHE["r"] = (name, notes)
            return _CACHE["r"]
        except Exception as e:                           # noqa: BLE001
            notes.append("%-8s %s: %s" % (mod + ":", type(e).__name__,
                                          str(e)[:160]))
    _CACHE["r"] = ("?", notes)
    return _CACHE["r"]


def backend():
    return probe()[0]


def require():
    """Exit with a readable message instead of a traceback mid-run."""
    name = backend()
    if name == "?":
        print(describe())
        print("    no usable backend, stopping (do not start a batch "
              "without one)")
        raise SystemExit(2)
    return name


def describe():
    name, notes = probe()
    out = ["backend: %s   python: %s" % (name, sys.executable)]
    out += ["    " + n for n in notes]
    if name == "?":
        out.append("    no backend importable.  Most common cause: this terminal "
                   "is not in the conda env.")
        out.append("    fix:  conda activate wangnengzhi   (prompt must show "
                   "(wangnengzhi))")
        out.append("    or call the env interpreter directly, e.g.")
        out.append("    C:\\Users\\Administrator\\miniconda3\\envs\\wangnengzhi"
                   "\\python.exe selftest.py")
        out.append("    easiest:  run selftest.py      (run.bat pins the "
                   "interpreter)")
        out.append("    check with: where python")
    return "\n".join(out)


def solve(sp, time_limit=120.0, gap=1e-6, threads=0, fix=None,
          phase1_limit=30.0):
    name, notes = probe()
    if name == "gurobi":
        return M.solve_gurobi(sp, time_limit=time_limit, gap=gap,
                              threads=threads, fix=fix,
                              phase1_limit=phase1_limit)
    if name == "highs":
        return M.solve_highs(sp, time_limit=time_limit, gap=gap)
    raise RuntimeError("no MIP backend\n" + describe() + "\n"
                       + "\n".join("    " + n for n in notes))


def lp(sp, time_limit=120.0):
    """Continuous relaxation."""
    isint0 = list(sp.isint)
    sp.isint = [0] * len(isint0)
    try:
        return solve(sp, time_limit=time_limit, gap=0.0)
    finally:
        sp.isint = isint0


def solve_fixed(sp, fix, time_limit=120.0):
    """Solve with {index: value} fixed, then restore the bounds."""
    idx = list(fix)
    lb0 = [sp.lb[i] for i in idx]
    ub0 = [sp.ub[i] for i in idx]
    for i in idx:
        sp.lb[i] = sp.ub[i] = float(fix[i])
    try:
        return solve(sp, time_limit=time_limit, gap=1e-6)
    finally:
        for i, l, u in zip(idx, lb0, ub0):
            sp.lb[i], sp.ub[i] = l, u
