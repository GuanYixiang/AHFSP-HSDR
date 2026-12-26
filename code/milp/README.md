# MILP 验证代码

本目录是 AHFSP-HSDR 的 MILP 模型与批量求解代码，用于最终结果中的 MILP 对照
（`data/results_milp2.csv`、`data/results_milp22.csv`，两次独立的 300 s 运行）。

正式结果使用 Gurobi。`solver.py` 也可退回 HiGHS，但求解行为和时长与 Gurobi 不同；
复现论文数值请使用 Gurobi。MILP 相关结果已经随包提供，通常不需要重跑。

## 文件

- `milp_v2.py`：完整模型（含 (LB) 有效不等式和热启动修复）；
- `milp_start.py`：从 DES 时间戳构造 phase-1 切入点；
- `solver.py`：Gurobi / HiGHS 后端；
- `run_batch.py`：批量并行、逐行写、可断点续跑的入口；
- `plan_batch.py`：只看规模与耗时预估；
- `selftest.py`、`diag_e.py`、`diag_start.py`、`iis.py`：自检与诊断；
- `des.py`、`verify.py`、`windows.py`：本目录求解器使用的解码器与校验器副本；
- `NOTE_29c29d_fix.md`：2026-11-29b 对 (29c)/(29d) 退化对的修复说明。

## 快速自检

需要 `gurobipy`（并配置好 Gurobi 许可）或 `highspy`。在仓库根目录执行，例如：

```bash
python code/milp/selftest.py data/instances_all/S1-00__n5-k2-m1-K1-u0-B1-nf1-U-x1-s0.json
```

`selftest.py` 检查 (LB) 是否抬升根松弛、DES 切入点是否被模型接受、以及解是否通过
`verify.check` 且 Cmax 等于 DES 值。

## 全量批量

约 1,560 个实例中只有 N≤200 的 700 个进入求解（N=320 约 1.2 GB/模型，N=1220 约 17 GB）：

```bash
python code/milp/run_batch.py --instances data/instances_all --solver gurobi \
  --jobs 12 --threads 1 --time-limit 300 --phase1 60 --max-N 200 --max-gb 32 \
  --out results_milp_rerun.csv --solutions sol_milp --verify
```

`run_batch.py` 逐行写出并按实例跳过已完成项，杀掉进程后可用同一命令续跑。
输出列与 `data/results_milp2.csv` 一致，可直接替换 `results_milp2.csv` 用于对照。
