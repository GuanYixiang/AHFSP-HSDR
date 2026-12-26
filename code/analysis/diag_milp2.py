# -*- coding: utf-8 -*-
"""Diagnostics for the two MILP runs (results_milp2.csv / results_milp22.csv)."""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
D2 = os.path.join(ROOT, "data")
pd.set_option("display.width", 220)

a = pd.read_csv(os.path.join(D2, "results_milp2.csv"))
b = pd.read_csv(os.path.join(D2, "results_milp22.csv"))
K = ["source_point", "source_seed"]
a = a[a.status != "SKIPPED_N"].set_index(K).sort_index()
b = b[b.status != "SKIPPED_N"].set_index(K).sort_index()
print("rows", len(a), len(b), "same index", a.index.equals(b.index))
j = a.add_suffix("_1").join(b.add_suffix("_2"), how="outer")
print("joined", len(j), "missing", j["obj_1"].isna().sum(), j["obj_2"].isna().sum())
print("\npair status:\n", pd.crosstab(j.status_1, j.status_2))
for c in ["des_cmax", "lb", "bound", "obj", "nodes", "gap_pct", "phase1_sec", "runtime"]:
    d = (j[c + "_1"] - j[c + "_2"]).abs()
    print("%-10s n_diff=%4d  max=%9.3f  rel_max=%.4f" % (c, (d > 1e-6).sum(), d.max(),
          (d / j[c + "_1"].abs().clip(lower=1e-9)).max()))
print("\nobj differ rows:")
dd = j[(j.obj_1 - j.obj_2).abs() > 1e-6]
print(dd[["status_1", "status_2", "obj_1", "obj_2", "bound_1", "bound_2", "des_cmax_1", "nodes_1", "nodes_2"]].to_string())
print("\nbound differ rows (all):")
db = j[(j.bound_1 - j.bound_2).abs() > 1e-6]
print(db[["status_1", "status_2", "obj_1", "obj_2", "bound_1", "bound_2"]].to_string())
print("\nOPTIMAL-OPTIMAL obj disagreement:",
      int(((j.status_1 == "OPTIMAL") & (j.status_2 == "OPTIMAL") & ((j.obj_1 - j.obj_2).abs() > 1e-6)).sum()))
print("obj < bound anywhere:", int((j.obj_1 < j.bound_1 - 1e-6).sum()), int((j.obj_2 < j.bound_2 - 1e-6).sum()))
print("violations:", j.violations_1.value_counts().to_dict(), j.violations_2.value_counts().to_dict())
print("\nrun1 only OPTIMAL:", ((j.status_1 == "OPTIMAL") & (j.status_2 != "OPTIMAL")).sum(),
      " run2 only OPTIMAL:", ((j.status_2 == "OPTIMAL") & (j.status_1 != "OPTIMAL")).sum())
print("phase1_sec identical:", np.allclose(j.phase1_sec_1, j.phase1_sec_2))
print("rows where a DES==obj but b doesn't:", int(((j.obj_1 - j.des_cmax_1).abs() < 1e-9).sum()),
      int(((j.obj_2 - j.des_cmax_2).abs() < 1e-9).sum()))
