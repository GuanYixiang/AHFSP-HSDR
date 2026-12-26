# -*- coding: utf-8 -*-
"""Parallel batch driver for the complete MILP (Gurobi, N cores, crash-safe).

2026-11-29a: three changes relative to the previous batch
---------------------------------------------------------
1. (LB) valid inequalities are part of the model (``build(..., lb_rows=True)``).
   Without them the root relaxation sits at 66 on an instance whose trivial
   workload bound is 287 and whose DES schedule is 403.
2. Every instance gets a MIP start built from the DES schedule
   (``milp_start.start_fix``): a 0.1-30 s phase-1 solve with the timestamps and
   the buffer ranks fixed, then the real solve.  Previously the solvers could
   not produce *any* feasible point, so every row was INFEASIBLE_OR_NO_SOL.
3. The status is explicit: INFEASIBLE / INF_OR_UNBD / UNBOUNDED when Gurobi
   proves it, TIME_LIMIT_NO_SOL when the limit is hit without an incumbent.

Parallelism and crash safety are unchanged: N worker processes, one Gurobi
thread each, one CSV row flushed immediately per finished instance, memory-aware
scheduling, resumable by rerunning the same command.
"""
import argparse
import csv
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

_PARENT_SYS_PATH = list(sys.path)


def _init_worker():
    for _p in reversed(_PARENT_SYS_PATH):
        try:
            if _p and _p not in sys.path:
                sys.path.insert(0, _p)
        except Exception:                        # noqa: BLE001
            pass


def check_gurobi():
    """Import Gurobi in the parent, so a broken install fails before spawning."""
    try:
        import gurobipy as gp
    except Exception as e:                       # noqa: BLE001
        print("!! cannot import gurobipy in the parent process: %r" % (e,))
        print("   python      : %s" % sys.executable)
        print("   sys.path[:6]: %s" % sys.path[:6])
        print("   most likely the terminal is not in the right environment:")
        print("       conda activate wangnengzhi      (the prompt must show it)")
        print("       where python                    (must be the env's python)")
        print("   if the interpreter is right but the package is broken, then")
        print("       python -m pip uninstall -y gurobipy")
        print("       python -m pip install --force-reinstall gurobipy")
        return False
    try:
        v = ".".join(str(x) for x in gp.gurobi.version())
    except Exception:                            # noqa: BLE001
        v = "?"
    print("gurobipy %s  from %s" % (v, gp.__file__))
    try:
        import gurobipy._batch                # noqa: F401
        print("  gurobipy._batch: ok")
    except Exception as e:                       # noqa: BLE001
        print("  !! gurobipy._batch missing (%r): the install is incomplete "
              "or two versions are mixed -- reinstall with pip" % (e,))
    return True


COLS = ["instance", "source_point", "source_seed", "n", "k", "m", "nf", "K",
        "kappa", "B", "N", "vars", "binaries", "integers", "rows", "status",
        "obj", "bound", "gap_pct", "des_cmax", "lb", "warm", "phase1",
        "phase1_sec", "runtime", "nodes", "violations", "seconds"]

# calibrated on measured models: binaries ~ 7.0 N^2, rows ~ 14.1 N^2
BIN_PER_N2 = 7.0
ROW_PER_N2 = 14.1
BYTES_PER_ROW = 220
BYTES_PER_BIN = 90
SOLVER_FACTOR = 3.0


def piece_count(o):
    return sum(int(q) * sum(int(d) for d in dj) for q, dj in zip(o["Q"], o["d"]))


def estimate_gb(N):
    bins = BIN_PER_N2 * N * N
    rows = ROW_PER_N2 * N * N
    return SOLVER_FACTOR * (rows * BYTES_PER_ROW + bins * BYTES_PER_BIN) / 1e9


def scan(path):
    with open(path, encoding="utf-8") as f:
        o = json.load(f)
    N = piece_count(o)
    return N, estimate_gb(N), o.get("source_point", ""), o.get("source_seed", "")


def solve_one(job):
    """Build + warm start + solve + verify one instance."""
    import milp_v2 as M
    from verify import check

    (path, solver, time_limit, gap, threads, max_N, warm, phase1,
     lb_on, params) = job
    with open(path, encoding="utf-8") as f:
        o = json.load(f)
    N = piece_count(o)
    base = dict(instance=o["name"], source_point=o.get("source_point", ""),
                source_seed=o.get("source_seed", ""), N=N,
                n=o["n"], k=len(o["d"][0]), m=o["m"], nf=o["nf"],
                K=o.get("K", 1), kappa=o["kappa"], B=o["B"])
    if max_N and N > max_N:
        return dict(base, status="SKIPPED_N", obj=None, bound=None,
                    gap_pct=None, runtime=0.0, nodes=None, violations="",
                    vars="", binaries="", integers="", rows="",
                    des_cmax="", lb="", warm="", phase1="skipped",
                    phase1_sec="", seconds=0.0), None

    inst = M.inst_from_json(o)
    sp, maps = M.build(inst, lb_rows=lb_on)
    sz = sp.size()
    lbv = maps.get("lb", {}).get("lb", None)
    t0 = time.time()

    fix = None
    des_cmax = None
    phase1_note = "off"
    if warm and solver == "gurobi":
        try:
            import milp_start
            fix, des_cmax, _meta = milp_start.start_fix(inst, sp, maps)
        except Exception as e:                    # noqa: BLE001
            phase1_note = "START_ERROR_%s" % type(e).__name__
            fix = None

    if solver == "gurobi":
        r = M.solve_gurobi(sp, time_limit=time_limit, gap=gap, msg=False,
                           threads=threads, fix=fix, phase1_limit=phase1,
                           params=params)
    else:
        r = M.solve_highs(sp, time_limit=time_limit, gap=gap, msg=False)

    row = dict(base, vars=sz["vars"], binaries=sz["binaries"],
               integers=sz["integers"], rows=sz["rows"],
               status=r["status"], obj=r["obj"], bound=r["bound"],
               gap_pct=(None if (r["obj"] is None or not r["bound"])
                        else (r["obj"] - r["bound"]) / abs(r["obj"]) * 100),
               des_cmax=des_cmax if des_cmax is not None else "",
               lb=lbv if lbv is not None else "",
               warm=r.get("warm", ""), phase1=r.get("phase1", phase1_note),
               phase1_sec=r.get("phase1_sec", ""),
               runtime=r.get("runtime"), nodes=r.get("nodes"),
               violations="", seconds=time.time() - t0)
    sched = None
    if r["x"] is not None:
        sch = M.schedule_from_solution(sp, maps, r["x"], inst)
        row["violations"] = len(check(inst, sch))
        sched = (inst.name, dict(obj=r["obj"], status=r["status"],
                                 Cmax=sch["Cmax"],
                                 piece_times={str(k2): v for k2, v in sch.items()
                                              if isinstance(k2, tuple)}))
    return row, sched


def load_done(out):
    done = set()
    if os.path.exists(out):
        try:
            with open(out, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r.get("instance"):
                        done.add(r["instance"])
        except Exception:                        # noqa: BLE001
            pass
    return done


def parse_params(s):
    out = {}
    for part in (s or "").split(","):
        part = part.strip()
        if not part or "=" not in part:
            continue
        k, v = part.split("=", 1)
        try:
            out[k.strip()] = int(v)
        except ValueError:
            try:
                out[k.strip()] = float(v)
            except ValueError:
                out[k.strip()] = v.strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--solver", default="gurobi", choices=("gurobi", "highs"))
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--time-limit", type=float, default=300.0,
                    help="seconds of the real solve, per instance")
    ap.add_argument("--phase1", type=float, default=60.0,
                    help="seconds for the warm-start restriction (0 = skip). "
                         "Normally 0.1-3 s, but S1-13/s8 needed 59 s on HiGHS")
    ap.add_argument("--gap", type=float, default=1e-6)
    ap.add_argument("--max-N", type=int, default=200,
                    help="skip instances with more pieces (0 = attempt all). "
                         "N=320 needs ~1.2 GB per model, N=1220 ~17 GB")
    ap.add_argument("--max-gb", type=float, default=32.0,
                    help="memory budget for the models built in parallel")
    ap.add_argument("--no-warm", action="store_true",
                    help="disable the DES starting point")
    ap.add_argument("--no-lb", action="store_true",
                    help="disable the (LB) valid inequalities")
    ap.add_argument("--params", default="",
                    help='extra Gurobi parameters, e.g. "Symmetry=2,MIPFocus=1"')
    ap.add_argument("--out", default="batch_results.csv")
    ap.add_argument("--solutions", default="")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    if a.solver == "gurobi":
        if not check_gurobi():
            print("!! stopping before spawning workers: no Gurobi in this "
                  "interpreter, the whole batch would fail row by row")
            return 3
    params = parse_params(a.params)
    warm = not a.no_warm
    lb_on = not a.no_lb

    files = sorted(glob.glob(os.path.join(a.instances, "*.json")))
    if not files:
        print("no *.json in %r" % a.instances)
        return 2
    done = load_done(a.out)
    todo = [f for f in files if os.path.basename(f)[:-5] not in done]
    if a.limit:
        todo = todo[:a.limit]
    print("%d instances, %d already in %s, %d to solve"
          % (len(files), len(done), a.out, len(todo)), flush=True)
    print("%d workers x %d thread(s), %.0f s solve (+%.0f s warm start), "
          "max-N %d, max-gb %.0f, lb=%s warm=%s params=%s"
          % (a.jobs, a.threads, a.time_limit, a.phase1, a.max_N, a.max_gb,
             lb_on, warm, params or "-"), flush=True)
    if not todo:
        print("nothing left to do")
        return 0

    t_scan = time.time()
    info = {}
    for p in todo:
        try:
            info[p] = scan(p)
        except Exception as e:                    # noqa: BLE001
            print("  cannot read %s: %s" % (os.path.basename(p), e), flush=True)
            info[p] = (0, 0.0, "", "")
    big = max(info.values(), key=lambda t: t[0])
    print("pre-scan %.1fs: N %d..%d, worst instance ~%.1f GB incl. solver"
          % (time.time() - t_scan, min(v[0] for v in info.values()), big[0],
             big[1]), flush=True)
    over = [p for p in todo if a.max_N and info[p][0] > a.max_N]
    if over:
        print("  %d instances exceed --max-N %d and will be marked SKIPPED_N"
              % (len(over), a.max_N), flush=True)

    if a.solutions:
        os.makedirs(a.solutions, exist_ok=True)
    fresh = not os.path.exists(a.out)
    fout = open(a.out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(fout, fieldnames=COLS, extrasaction="ignore")
    if fresh:
        w.writeheader()
        fout.flush()
    else:
        print("  appending to an existing %s -- COLS changed in 2026-11-29a, "
              "use a fresh --out if it was written by an older version"
              % a.out, flush=True)

    order = sorted(todo, key=lambda p: info[p][0])
    pending = [(p, a.solver, a.time_limit, a.gap, a.threads, a.max_N,
                warm, a.phase1, lb_on, params) for p in order]
    queued = {j[0]: j for j in pending}

    t0 = time.time()
    n_done = n_opt = n_skip = n_bad = n_warm = n_nosol = 0
    per = []
    finished = set()
    pass_no = 0
    while queued and pass_no < 3:
        pass_no += 1
        if pass_no > 1:
            print("  restarting the pool for %d unfinished instances"
                  % len(queued), flush=True)
        running = {}
        try:
            with ProcessPoolExecutor(max_workers=a.jobs,
                                     initializer=_init_worker) as ex:
                while queued or running:
                    while queued and len(running) < a.jobs:
                        p = next(iter(queued))
                        g = info[p][1]
                        used = sum(x[1] for x in running.values())
                        if running and used + g > a.max_gb:
                            break
                        job = queued.pop(p)
                        running[ex.submit(solve_one, job)] = (job, g)
                    if not running:
                        p = next(iter(queued))
                        job = queued.pop(p)
                        running[ex.submit(solve_one, job)] = (job, info[p][1])
                    done_f, _ = wait(list(running), return_when=FIRST_COMPLETED)
                    for fu in done_f:
                        job, g = running.pop(fu)
                        src = os.path.basename(job[0])[:-5]
                        try:
                            row, sched = fu.result()
                        except Exception as e:     # noqa: BLE001
                            print("  FAILED %s: %s: %s"
                                  % (src, e.__class__.__name__, str(e)[:90]),
                                  flush=True)
                            w.writerow(dict(instance=src, N=info[job[0]][0],
                                            status="FAILED_%s"
                                                   % e.__class__.__name__))
                            fout.flush()
                            finished.add(src)
                            n_bad += 1
                            continue
                        w.writerow({c: row.get(c, "") for c in COLS})
                        fout.flush()
                        finished.add(src)
                        n_done += 1
                        per.append(row.get("seconds") or 0.0)
                        st = str(row["status"])
                        if st in ("OPTIMAL",):
                            n_opt += 1
                        if st == "SKIPPED_N":
                            n_skip += 1
                        if row.get("obj") in (None, ""):
                            n_nosol += 1
                        if str(row.get("warm")) == "1":
                            n_warm += 1
                        if sched and a.solutions:
                            nm, payload = sched
                            with open(os.path.join(a.solutions, nm + ".json"),
                                      "w", encoding="utf-8") as fh:
                                json.dump(payload, fh, ensure_ascii=False,
                                          indent=1)
                        left = len(todo) - len(finished)
                        eta = (sum(per) / max(1, len(per))) * left / max(1, a.jobs)
                        print("[%4d/%4d] %-42s %-18s obj %-9s bnd %-9s "
                              "warm %s  %6.1fs  N=%-4s  elapsed %5.0fs  eta %5.0fs"
                              % (n_done, len(todo), row["instance"], st,
                                 ("%.1f" % row["obj"]) if row["obj"] not in
                                 (None, "") else "-",
                                 ("%.1f" % row["bound"]) if row["bound"] not in
                                 (None, "") else "-",
                                 row.get("warm", "-"),
                                 (row.get("seconds") or 0.0), row.get("N", ""),
                                 time.time() - t0, eta), flush=True)
        except Exception as e:                     # noqa: BLE001
            print("  pool broke (%s: %s); %d finished so far"
                  % (e.__class__.__name__, str(e)[:90], len(finished)),
                  flush=True)
            time.sleep(1.0)
            queued = {p: j for p, j in queued.items()
                      if os.path.basename(p)[:-5] not in finished}
    fout.close()

    if queued:
        print("still unfinished after %d passes: %d" % (pass_no, len(queued)))
    print("done %d (optimal %d, with incumbent %d, no solution %d), "
          "skipped N %d, failed %d, wall %.0fs -> %s"
          % (n_done, n_opt, n_warm, n_nosol, n_skip, n_bad,
             time.time() - t0, a.out))
    if a.verify:
        viol = 0
        with open(a.out, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("violations"):
                    viol += int(r["violations"])
        print("verifier violations in %s: %d" % (a.out, viol))
    return 0


if __name__ == "__main__":
    sys.exit(main())
