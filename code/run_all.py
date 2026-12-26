# -*- coding: utf-8 -*-
"""One command that runs the three supplementary experiments in sequence.

Order is cheap -> expensive, so results land early:
    1. gate_grid   (dense reserve grid)       ~5-8 min
    2. neh_rule    (constructive baseline)    ~5-10 min
    3. ig_search   (insertion search)         ~2-3 h

Safety properties
-----------------
* every stage writes its CSV row by row and flushes (crash-safe);
* re-running the same command resumes: each stage skips the (point, seed)
  pairs already present in its output file, so a reboot or a killed job only
  costs the rows in flight;
* stages are independent: if one fails the next still runs, and the exit code
  at the end is non-zero so you notice;
* stdout of every stage is streamed to the terminal *and* appended to
  logs/<stage>.log, so `tail -f` works while it runs;
* at the end (and on demand) `make_summary.py` builds the three result tables.

Typical use on the server (from the folder that contains instances_all/):

    nohup python -u run_all.py --jobs 12 > run_all.out 2>&1 &
    tail -f run_all.out            # watch
    python make_summary.py         # rebuild the three tables at any time

Smoke test (three instances per stage, separate outputs):

    python run_all.py --limit 3 --jobs 3 --prefix smoke_
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

STAGES = [
    # (name, script, default out file, extra args)
    ("gate_grid", "gate_grid.py", "results_gate_grid.csv", []),
    ("neh_rule", "neh_rule.py", "results_neh.csv", []),
    ("ig_search", "ig_search.py", "results_ig_retr.csv",
     ["--gate", "retr"]),
]


def find_instances(explicit=""):
    cands = ([explicit] if explicit else []) + [
        os.path.join(os.getcwd(), "instances_all"),
        os.path.join(HERE, "instances_all"),
        os.path.join(HERE, "..", "instances_all"),
        os.path.join(HERE, "..", "data", "instances_all")]
    for cand in cands:
        if cand and os.path.exists(os.path.join(cand, "manifest.csv")):
            return os.path.abspath(cand)
    return None


def preflight(a):
    ok = True
    if not os.path.exists(os.path.join(HERE, "des.py")):
        print("[preflight] MISSING des.py next to this script")
        ok = False
    inst = find_instances(a.instances)
    if inst is None:
        print("[preflight] MISSING instances_all/manifest.csv "
              "(run from the folder that contains it, or pass --instances)")
        ok = False
    else:
        print("[preflight] instances: %s" % inst)
    if a.stages.count("ig") and not os.path.exists(
            os.path.join(os.getcwd(), a.budget_table)) and not os.path.exists(
            os.path.join(HERE, a.budget_table)):
        print("[preflight] MISSING %s (needed by ig_search)" % a.budget_table)
        ok = False
    return ok, inst


def run_stage(name, script, out, extra, a, inst):
    logdir = os.path.join(os.getcwd(), "logs")
    os.makedirs(logdir, exist_ok=True)
    log = os.path.join(logdir, name + ".log")
    cmd = [a.python, "-u", os.path.join(HERE, script),
           "--out", a.prefix + out, "--jobs", str(a.jobs)]
    if inst:
        cmd += ["--instances", inst]
    if a.prefix and a.fresh:
        cmd += ["--fresh"]
    if a.limit:
        cmd += ["--limit", str(a.limit)]
    if name == "ig_search":
        cmd += ["--budget-table", os.path.join(os.getcwd(), a.budget_table)]
        if a.ig_scale != 1.0:
            cmd += ["--scale", str(a.ig_scale)]
    cmd += extra

    print("\n" + "=" * 72)
    print("[%s] start  %s" % (name, time.strftime("%H:%M:%S")))
    print("[%s] %s" % (name, " ".join(cmd)))
    print("[%s] log -> %s" % (name, log))
    print("=" * 72)
    sys.stdout.flush()

    t0 = time.perf_counter()
    with open(log, "a", encoding="utf-8") as lf:
        lf.write("\n\n### %s  %s\n" % (name, time.strftime("%Y-%m-%d %H:%M:%S")))
        lf.flush()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, cwd=os.getcwd(),
                             text=True, bufsize=1,
                             errors="replace")
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        rc = p.wait()
    el = time.perf_counter() - t0
    print("[%s] exit=%d  %.1f min" % (name, rc, el / 60.0))
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description="run the three supplementary experiments")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--stages", default="gate,neh,ig",
                    help="comma list: gate,neh,ig (order is fixed)")
    ap.add_argument("--limit", type=int, default=0, help="smoke test")
    ap.add_argument("--prefix", default="", help="prefix for output files")
    ap.add_argument("--fresh", action="store_true",
                    help="truncate the outputs (otherwise resume)")
    ap.add_argument("--ig-scale", type=float, default=1.0,
                    help="multiply the IG budget (smoke tests only)")
    ap.add_argument("--budget-table",
                    default=os.path.join(os.path.dirname(HERE), "data",
                                         "osra_evals.csv"))
    ap.add_argument("--instances", default="",
                    help="instances_all folder (default: search cwd)")
    ap.add_argument("--stop-on-fail", action="store_true")
    ap.add_argument("--no-summary", action="store_true")
    a = ap.parse_args(argv)

    sel = [s.strip() for s in a.stages.split(",") if s.strip()]
    todo = [s for s in STAGES if s[0].split("_")[0] in sel or
            (s[0] == "ig_search" and "ig" in sel)]
    if not todo:
        print("no stage selected")
        return 2

    ok, inst = preflight(a)
    if not ok:
        return 2

    print("stages: %s | jobs=%d | prefix=%r | limit=%d"
          % (", ".join(s[0] for s in todo), a.jobs, a.prefix, a.limit))
    t0 = time.perf_counter()
    failed = []
    for name, script, out, extra in todo:
        if name == "neh_rule" and "neh" not in sel:
            continue
        if name == "gate_grid" and "gate" not in sel:
            continue
        rc = run_stage(name, script, out, extra, a, inst)
        if rc != 0:
            failed.append((name, rc))
            print("[%s] FAILED (exit %d)" % (name, rc))
            if a.stop_on_fail:
                break
        if not a.no_summary:
            try:
                subprocess.run([a.python, "-u",
                                os.path.join(HERE, "make_summary.py"),
                                "--prefix", a.prefix],
                               cwd=os.getcwd(), check=False)
            except Exception as e:                            # noqa: BLE001
                print("[summary] skipped: %s" % e)

    print("\n" + "=" * 72)
    print("total %.1f min | failed stages: %s"
          % ((time.perf_counter() - t0) / 60.0,
             ", ".join("%s(%d)" % f for f in failed) if failed else "none"))
    print("outputs: %s" % ", ".join(a.prefix + s[2] for s in todo))
    print("tables : summary/")
    print("=" * 72)
    return 0 if not failed else 1


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
