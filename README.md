# AHFSP-HSDR 实验代码与数据

本目录是 AHFSP-HSDR（多级缓冲阻塞、机器人与 AGV 协同搬运的 CDU 总装车间混合流水车间调度）
最终实验代码、实例、最终数据与汇总结果的打包。只包含可公开的实验资产，不包含稿件正文。

## 目录结构

```text
.
├─ code/                        最终实验代码
│  ├─ des.py, windows.py, ...   离散事件解码器、校验器、规则/门控实现
│  ├─ run_plan.py               主实验：M1（六规则门控）与 M2（等预算 SA）
│  ├─ gate_grid.py 等           补充实验：加密 R 网格、NEH、IG、规则选择阶梯
│  ├─ analysis/                 汇总表、统计检验与作图脚本
│  └─ milp/                     MILP 验证代码（单独说明见 code/milp/README.md）
├─ data/
│  ├─ instances_all/            1,560 个实例 JSON + manifest.csv
│  ├─ design_points.csv         156 个设计点（九块设计）
│  ├─ results_*.csv             最终结果（见下表）
│  ├─ osra_evals.csv            OSRA 的每实例结果与评估次数（SA/IG 的预算来源）
│  └─ tables/                   汇总表（T0–T20、R0–R6、master_1560.csv 等）
├─ figures/                     最终图（F0–F12、FR1–FR3）
└─ README.md
```

## 环境与依赖

- 实验运行代码：Python 3.7+，**零第三方依赖**（`des.py`、`run_rollout3.py`、`sa_budget.py`、
  `gate_grid.py`、`ig_search.py`、`neh_rule.py` 等）。
- 分析/作图：`numpy`、`pandas`、`scipy`、`matplotlib`。本包在
  Python 3.8.8 / numpy 1.24.4 / pandas 2.0.3 / scipy 1.10.1 / matplotlib 3.3.4 下验证：
  重算得到的表和图与本包包含的版本一致。
- MILP：`gurobipy`（正式结果使用 Gurobi，300 s）；也可退回 HiGHS（`highspy`）。
  不需要重跑 MILP 即可使用本包的结果数据。

## 快速使用

以下命令均在仓库根目录执行。

### 1. 从原始结果重算全部汇总表和图

```bash
python code/analysis/analyze_all.py
python code/analysis/analyze_interaction.py
python code/analysis/analyze_resource.py
python code/analysis/block_profile.py

python code/analysis/make_figures.py
python code/analysis/make_figures_interaction.py
python code/analysis/make_figures_resource.py
python code/analysis/make_figure_scheme.py
```

顺序有依赖：`analyze_all.py` 生成 `data/tables/master_1560.csv`，后续交互/资源分析和作图都读它。
运行会重写 `data/tables/` 和 `figures/` 中对应文件；不运行也不影响直接使用本包。

补充实验的汇总表和规则选择阶梯：

```bash
python code/make_summary.py --dir data --out tables/supplementary
python code/selector_ladder.py        # 写 data/tables/selector_ladder_full.md
python code/selector_ladder.py --no-json   # 只用设计因子，写 selector_ladder_design.md
```

`selector_ladder.py` 不做 DES（离线统计学习实验），数分钟以内完成。

### 2. 单实例冒烟测试

验证代码能在当前机器跑通，不等于重跑全量：

```bash
python code/gate_grid.py --instances data/instances_all --limit 2 --grid 0,1,5 --out smoke_gate.csv --fresh --jobs 2
python code/run_rollout3.py --instances data/instances_all --limit 1 --base mwkr --gate retr --guard --out smoke_m1.csv --fresh --jobs 1
```

### 3. 重跑实验（可选，耗时）

主实验（M1 六条规则 + 等预算 SA）约 **116 核·时**；`run_plan.py` 把结果写到当前目录，
并会自动跳过当前目录中已完整的 stage。要真正重跑，建议先进入一个空目录，例如
（在仓库根目录下执行）：

```bash
mkdir rerun
cd rerun
python ../code/run_plan.py --instances ../data/instances_all --jobs 12
```

补充实验一键运行（18 点门控网格 → NEH → 插入邻域搜索，约 2–3 小时；结果写到当前目录，
会逐行写、可断点续跑）：

```bash
python code/run_all.py --jobs 12
```

完整实验细节见各脚本头部说明。`run_all.py` 会自动寻找 `data/instances_all` 和
`data/osra_evals.csv`。

## 实例与设计

- 设计：**156 个设计点 × 10 个种子 = 1,560 个实例**（`data/instances_all/`）。
  每个设计点的 10 个种子不是“同算例跑 10 次”：每个种子对工时做 ±1 分钟扰动，
  生成不同的实例；所有算法在同一实例、同一平局键（tie-break key）上比较。
- 九个设计块（`data/design_points.csv`）：

| 块 | 设计 | 点数 | 主要用途 |
|---|---|---:|---|
| S1 | 2^(9−4) 部分析因（分辨率 IV） | 32 | 筛查主效应 |
| S2 | Box–Behnken 响应面 | 27 | 曲率与两两交互 |
| S3 | 随机留出 | 20 | 任意配置上的外推（描述性） |
| S3K | k=15 规模确认 | 30 | 产品族数放大后的确认 |
| T1 | κ×K×ρ_flow 扫描 | 24 | 货位/车队的边际收益 |
| T2 | 等成本 R=m+K+κ=4 | 5 | 同成本配置排序 |
| T3 | 受控理论组 | 9 | 解码器能否达到下界 |
| T4 | 工时尺度扰动 α∈{0.5,1.5} | 6 | 只缩放 t^S 的敏感性 |
| T4b | T4 的 α=1 参照格 | 3 | 同种子链参照 |

- 块内可比、块间不可比：各块钉死的参照点不同。
- 按实例内容去重后为 **1,249 个唯一实例**；T3、S3K、S2 和少量跨块存在内容重复行。
  汇总表中的 `keep`、`group_size` 列给出了去重标记；`R0_duplication.*` 和 `R6_dedup_effect.*`
  是按去重集重算的敏感性结果。

## 最终结果文件（`data/`）

| 文件 | 行数 | 内容 |
|---|---:|---|
| `results_m1_{mwkr,spt,lpt,fcfs,deadline,rnd}.csv` | 各 1,560 | 六条规则 + retrieve-first 门控 |
| `results_sa_budget.csv` | 1,560 | 等预算 SA，官方门控 |
| `results_sa_budget_retr.csv` | 1,560 | 等预算 SA，retrieve-first 门控 |
| `osra_evals.csv` | 1,560 | OSRA 的 Cmax、决策点数 `decisions`、评估次数 `evals` |
| `results_gate_grid.csv` | 28,080 | 18 个 reserve 门控 × 1,560 实例（长表） |
| `results_ig_retr.csv` | 1,560 | 插入邻域搜索（IG），等预算 |
| `results_neh.csv` | 1,560 | NEH 改编版（retrieve-first / 官方门控两版） |
| `results_milp2.csv`、`results_milp22.csv` | 各 1,560 | 两次独立 Gurobi MILP 运行（300 s） |
| `results_full_fixed.csv` | 9,360 | 第一轮六条规则（官方门控）+ 有效下界 `lb` |
| `results_r999.csv` | 1,560 | 第三轮 MWKR + retrieve-first |

所有含 `util_fa` 列的结果文件均已按统一口径 `util_fa = busy_f / (k·n_f·Cmax)` 修正；
`Cmax` 与原始运行完全一致，修复未重跑 DES（详见 `data/tables/T0_summary_nonmilp.md`、
`R0_duplication.md` 以及 `code/analysis/fix_util_fa.py` 的文件头说明）。请**不要**再对
`data/` 整体运行 `fix_util_fa.py`，否则会重复除以 k。

一些关键列：

- `point` / `seed`：设计点与种子；两者唯一确定一个实例。
- `cmax`：最终目标值。对带 guard 的行，`cmax = min(cmax_base, cmax_rollout)`。
- `cmax_base`、`cmax_rollout`：基准与待比较策略的 Cmax；`guard_used`=1 表示 guard 取了基准。
- `gate`：`thresh` 为官方 0.5B 阈值门控，`retr` 为 retrieve-first，`reserve` 为保留 R 件的门控。
- `viol`：独立校验器的约束违反条数；最终数据均为 0（MILP 文件用 `violations`，同样为 0）。
- `status`：`OK` 表示正常完成；MILP 还包含 `TIME_LIMIT` / `OPTIMAL` / `SKIPPED_N`。
- `evals`：该方法的 DES 评估次数；SA/IG 的预算与 OSRA 在该实例上的 `evals` 对齐。

### 方法与变量

时间为分钟，目标函数为最小化最大完工时间 `Cmax`。

- 静态规则：`MWKR`、`SPT`、`LPT`、`FCFS`、`DEADLINE`、`RND`。
- `thresh`：官方门控（缓冲区占用 ≥ 0.5B 才存）；`retr`：只要取得出就不存（retrieve-first）；
  `reserve(R)`：仅当可取件数 > R 才存；`guard`：对两个方案取逐实例较好值。
- `V0`：六条静态规则在官方门控下的逐实例最优；`V5u`：六条规则在 retrieve-first 下、
  无 guard 的逐实例最优（6 次 DES），`V5` 是加 guard 后的版本（12 次 DES）；
  `Rinf_u` / `Rinf` 分别是 MWKR + retrieve-first 的无 guard / 有 guard 版本。
- `OSRA`：逐决策一步前瞻的 rollout；`SA` / `SA+retr`：等预算模拟退火；
  `IG`：插入邻域搜索；`NEH`：两级代理构造式优先级。

### 汇总表

`data/tables/` 包含可直接阅读的 CSVs/Markdown：

- `T0_summary_nonmilp.*`、`T1_methods.*`：非 MILP 方法总览与方法表；
- `T2_blocks.*`、`T20_blocks_profile.*`：九个设计块与其实测因子画像；
- `T3_lbgap.*`、`T4_milp.*`、`T4b_milp_repro.*`：下界间距与 MILP 覆盖/复现性；
- `T5_stats.*`–`T12_bootstrap.*`：配对检验、秩、因子分解、机制与分位数；
- `T13_sa_retr_*`、`T14_gain_by_condition.*`–`T19_niche.*`：交互、方差解释与反例；
- `R0_duplication.*`–`R6_dedup_effect.*`：资源侧（AS/RS 容量、配比、瓶颈、去重）；
- `master_1560.csv`、`resource_master_dedup.csv`、`resource_master_all1560.csv`：逐实例主表；
- `selector_ladder_{design,full}.md`：规则选择决策阶梯（留一设计块交叉验证）；
- `supplementary/`：18 点门控响应曲线、IG/SA、NEH 三张补充表（`make_summary.py` 生成）。

## MILP 验证

最终 MILP 结果文件已经包含在 `data/`。模型与批量运行代码在 `code/milp/`，运行方式和
依赖见 [`code/milp/README.md`](code/milp/README.md)。正式结果使用 Gurobi、每实例 300 s；
`milp_v2.py`、`milp_start.py`、`solver.py`、`run_batch.py` 是主要入口。模型修复说明见
`code/milp/NOTE_29c29d_fix.md`。

## 数据检查

- 带 `status` 的模拟结果文件：所有 `status=OK`；所有含 `viol` 列的文件 `viol=0`。
- MILP：每次运行 1,560 行，其中 860 行因 `N>200` 标记为 `SKIPPED_N`，700 行为实际求解
  （`TIME_LIMIT` 609/608 行，`OPTIMAL` 91/92 行），`violations=0`。
- 所有含 `util_fa` 的结果文件最大值 < 1（最大约 0.659）。

## 使用说明

本目录可直接作为 Git 仓库根目录。`data/instances_all/` 有 1,560 个 JSON 文件，建议用
Git 命令行添加和推送，而不是在网页上逐个拖拽上传。引用本代码或数据时请引用对应论文。
