# -*- coding: utf-8 -*-
"""Repair the `util_fa` column of the DES result CSVs.

Why
    des.py:491 computes  util_fa = busy_f / (nf * Cmax),  but the model has
    k families x nf lines = k*nf final-assembly workstations (des.py:122
    builds one `ws_free[(j, f)]` per family x line).  The value is therefore
    overstated by exactly k and can exceed 1 (33% of the gate-grid rows do).

Fix
    util_fa /= k        (exact, no DES re-run needed: busy_f and Cmax are
                         unchanged, only the denominator was wrong)

Usage
    python fix_util_fa.py <folder> [<folder> ...]
    python fix_util_fa.py --dry <folder>      # report only, change nothing

Notes
    * files without both `util_fa` and `k` are skipped untouched
      (MILP CSVs, osra_evals.csv);
    * every modified file is backed up once as `<name>.pre_util_fa_fix.bak`;
    * the round-1 file `results_full_fixed.csv` already used the correct
      denominator (k*nf) -- do NOT run this on it.  It has the opposite bug in
      `util_line` (missing /m), which is harmless because no table uses it;
    * the running script is idempotent only if you keep the .bak files: a
      second run would divide again.
"""
import csv
import glob
import os
import sys


def utf8_bom(path):
    with open(path, "rb") as f:
        return f.read(3) == b"\xef\xbb\xbf"


def fix(path, dry=False):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    cols = list(rows[0].keys())
    if "util_fa" not in cols or "k" not in cols:
        return None
    before = max((float(r["util_fa"]) for r in rows if r["util_fa"]), default=0.0)
    n_over = sum(1 for r in rows if r["util_fa"] and float(r["util_fa"]) > 1.0)
    for r in rows:
        if r["util_fa"]:
            k = float(r["k"])
            r["util_fa"] = "%.10g" % (float(r["util_fa"]) / k)
    after = max((float(r["util_fa"]) for r in rows if r["util_fa"]), default=0.0)
    if not dry:
        bak = path + ".pre_util_fa_fix.bak"
        if not os.path.exists(bak):
            with open(path, "rb") as src, open(bak, "wb") as dst:
                dst.write(src.read())
        with open(path, "w", encoding="utf-8-sig" if utf8_bom(path) else "utf-8",
                  newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    return dict(file=os.path.basename(path), rows=len(rows), over1=n_over,
                before=before, after=after)


def main(argv):
    dry = "--dry" in argv
    dirs = [a for a in argv if not a.startswith("--")]
    if not dirs:
        print(__doc__)
        return 2
    total = 0
    for d in dirs:
        print("\n== %s%s" % (d, "  (dry run)" if dry else ""))
        for p in sorted(glob.glob(os.path.join(d, "*.csv"))):
            r = fix(p, dry)
            if r is None:
                continue
            total += 1
            print("  %-34s rows %6d  util_fa>1 %5d   max %.3f -> %.3f"
                  % (r["file"], r["rows"], r["over1"], r["before"], r["after"]))
    print("\nfiles %s: %d" % ("checked" if dry else "fixed", total))
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main(sys.argv[1:]))
