# ECARGO - 云制造服务组合与优化框架

## 项目概述

ECARGO 用于研究云制造中的服务组合与优化选择（SCOS）。项目将候选服务的资质、处理时间和可用容量，与任务需求及完成时间上限共同建模为整数资源分配问题，在满足约束的可行方案中优化服务质量。

## 致谢与来源

本项目基于 [ouylx/ECARGO](https://github.com/ouylx/ECARGO) 的 ECARGO 框架进行重构与二次开发，特此感谢原作者欧阳利鑫的贡献。

## 项目功能

- 支持并行、串行、选择、循环及混合任务结构。
- 提供 GMRATC 精确求解，以及 NSGA-II、GA、PSO 和 Greedy 四种对照算法。
- 支持图 7 固定实例、图 8 随机实例的算法比较、完成时间约束统计检验、时间上限敏感性分析和制式机床案例。
- 保存实际输入、分配矩阵、运行参数、求解状态和统计结果，支持复用已保存的实验实例及重绘结果。

## 算法实现

### GMRATC（GMRA with Time Constraints）

使用 PuLP 建立整数规划模型并通过 Gurobi 求解。模型约束任务需求、服务容量、最低资质和任务完成时间。项目另提供基础质量模型，以及 S1、S2、S3、S4、S12 和 S1234 等不同任务结构的模型。

### NSGA-II

采用非支配排序，考虑服务质量和任务完成时间两个评价目标。图 8 对照实验使用同一组输入与完成时间上限，并对返回方案进行可行性检查。

### GA、PSO 和 Greedy

- **GA** 使用遗传算法，以选择、交叉和变异搜索资源分配方案。
- **PSO** 使用粒子群优化算法更新候选方案。GA 和 PSO 都把完成时间上限作为硬约束；超时量仅用于排序不可行候选。
- **Greedy** 使用贪心策略构造分配方案，作为启发式对照。启发式方法不保证找到全局最优解，也可能未找到可行解。

## 目录结构

```text
ECARGO_Cloud-Manufacturing/
├── src/
│   └── ECARGO/                 # 可安装的 Python 包
│       ├── solvers/
│       │   ├── exact/           # GMRA 基础模型和各结构的 GMRATC 模型
│       │   └── heuristics/      # NSGA-II、GA、PSO、Greedy 和共享逻辑
│       ├── runners/             # 单实例运行入口
│       ├── experiments/         # 对比、统计检验、敏感性分析和绘图
│       ├── case_study/          # 制式机床案例
│       ├── resources/
│       │   ├── benchmark/        # Q1、Q2 基准矩阵（NPY 和 CSV）
│       │   ├── config/           # 场景和搜索参数（JSON）
│       │   └── case_study/       # 案例质量和耗时数据（CSV）
│       ├── GMRATC/              # 旧版包内导入路径
│       ├── runtime.py           # 输入校验、路径和输出管理
│       └── scenarios.py         # 固定与随机实验场景
├── tests/
│   ├── test_heuristics.py       # GA 和 PSO 回归检查
│   └── test_nsga2.py            # NSGA-II 回归检查
├── GMRATC/                     # 旧版模型脚本入口
├── experiments/                # 旧版实验脚本入口
├── Case_study/                 # 旧版机床案例入口
├── outputs/                    # 本地运行时生成，不纳入版本控制
├── pyproject.toml              # 打包和安装配置
├── requirements.txt            # 运行依赖
├── .gitignore
├── LICENSE
└── README.md
```

根目录还保留 `GA_S1234.py`、`PSO_S1234.py`、`plot_graph.py` 等兼容脚本；上图省略了单个兼容模块。

## 安装说明

项目要求 Python 3.10 或以上，已在 Windows 的 Python 3.13.3 上验证。运行依赖包括 NumPy、pandas、Matplotlib、SciPy、PuLP 和 `gurobipy`。在仓库根目录创建虚拟环境并安装：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

在 macOS 或 Linux 上使用：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

下文的 `python` 指虚拟环境中的解释器。也可使用 `python -m pip install .` 进行普通安装。调用 Gurobi 求解前，请按 [Gurobi 官方文档](https://docs.gurobi.com/) 配置可用许可证。

## 使用方法

### 基本用法

`Q1` 是服务质量矩阵，`Q2` 是单位工作量的处理时间矩阵，两者的行对应候选服务、列对应任务。`L` 是各任务的工作量需求，`La` 是各服务的可用容量。`t` 是整个任务系统的完成时间上限，`q` 是最低资质门槛，`P` 按选择任务的索引顺序提供各分支的概率，`cycle_time` 是循环次数。四类任务列表使用从 0 开始的索引，并将任务划分为互不重叠的四组。

```bash
# S1 并行结构；同一目录还提供 S2、S3、S4 和 S12
python -m ECARGO.solvers.exact.s1 --quiet

# 图 7：使用随包提供的固定输入求解
python -m ECARGO.runners.s1234 --scenario figure7 --quiet

# 制式机床案例
python -m ECARGO.case_study.machine_tool
```

### 运行实验

```bash
# 图 8：用一个规模、一组实例快速比较五种方法
python -m ECARGO.experiments.compare_algorithms --m-values 8 --groups 1 --seed 123 --quiet --no-show --no-latest

# 表 16：比较严格时间上限与实际不限制求解的对照
python -m ECARGO.experiments.statistical_validation --groups 50 --seed 123 --quiet

# 完成时间上限敏感性分析
python -m ECARGO.experiments.time_sensitivity --scenario figure7 --quiet --no-show

# 回归测试，无需实际调用 Gurobi 求解
python -m unittest discover -s tests
```

图 8 完整实验默认比较 8 至 30 个候选服务，服务数每次增加 2，每个规模尝试 50 组。五种方法在同一组内共用任务与服务输入及完成时间上限。用 `--input-run` 指定历史批次可复用实际输入和上限；单独运行 GA 或 PSO 时，可用 `--instance-dir` 指定该批次下某组实例的目录。

### 输出与可视化

从仓库直接运行或使用可编辑安装时，结果默认写入仓库的 `outputs/`；普通安装则默认写入当前工作目录下的 `outputs/`。大多数实验支持 `--output-dir`。主要输出包括分配矩阵 `T`、服务质量目标值、任务完成时间和算法求解耗时；后三者应分别解读。图 8 批次包含逐组结果、时间及精度汇总和成功率，统计检验批次包含 `Table16_recomputed.csv`。

```bash
python -m ECARGO.experiments.plot_comparison --input-dir "path/to/figure8/run" --no-show
```

## 注意事项

1. 安装 `gurobipy` 不等于已配置可用许可证。GA 和 PSO 复用现有实例时不需要调用 Gurobi；新生成的图 8 实例仍需用 Gurobi 求出质量基准以确定时间上限。
2. 过严的时间上限可能使模型无可行解；启发式在预算内未找到可行解，也不代表模型一定无解。复现实验时优先复用保存的实际输入，而不仅是随机种子。
3. 旧脚本和导入路径仍可用。新版机床案例默认写到 `outputs/case_study/SCOS1234_T.csv`，旧入口默认写到 `Case_study/SCOS1234_T.csv`；两者都可用 `--output` 指定其他路径。

## 许可证

项目代码采用 [MIT License](LICENSE)。Gurobi 单独授权，第三方软件和数据遵循其各自的许可或使用条款。
