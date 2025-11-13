# ECARGO - 增强型协同代理资源分配与任务协作优化框架

## 项目概述

ECARGO (Enhanced Collaborative Agent Resource and Task Optimization) 是一个用于求解复杂协同任务环境下多代理资源分配问题的优化框架。该框架实现了多种先进算法来解决包含并行、串行、选择和循环等复杂任务结构的资源优化分配问题，旨在最大化任务完成质量的同时满足时间约束和资源限制。

## 项目功能

- 支持多种任务结构：并行任务、串行任务、选择任务和循环任务
- 实现多种优化算法：
  - GMRATC (基于Gurobi的混合整数规划算法)
  - NSGA-II (非支配排序遗传算法II)
  - Greedy (贪心算法)
- 多目标优化：平衡任务完成质量和时间约束
- 性能评估和可视化比较

## 算法实现

### GMRATC (GMRA with Time Constraints)

基于Gurobi优化器的混合整数规划算法，能够精确求解资源分配问题，考虑以下约束：
- 任务质量约束：确保代理具备执行任务所需的最低能力水平
- 资源约束：每个代理的总工作负载不超过其能力上限
- 任务需求约束：每个任务必须分配足够的资源
- 时间约束：确保任务完成时间在规定限制内

### NSGA-II

非支配排序遗传算法II，用于处理多目标优化问题，主要目标是：
- 最大化任务完成质量
- 最小化任务完成时间

### Greedy

贪心启发式算法，提供快速但可能非最优的解决方案。

## 目录结构

```
ECARGO/
├── GMRATC/              # GMRATC算法目录
│   ├── GMRATC_S1.py     # 仅包含并行任务结构的GMRATC算法
│   ├── GMRATC_S2.py     # 仅包含串行任务结构的GMRATC算法
│   ├── GMRATC_S3.py     # 仅包含选择任务结构的GMRATC算法
│   ├── GMRATC_S4.py     # 仅包含循环任务结构的GMRATC算法
│   ├── GMRATC_S12.py    # 包含并行和串行任务结构的GMRATC算法
│   └── GMRATC_S1234.py  # 包含所有任务结构的GMRATC算法
├── experiments/         # 实验脚本目录
│   ├── GMRATC_TimeConstraint_Experiment.py  # 时间约束实验脚本
│   ├── GMRATC_statistical_validation.py    # 统计验证脚本
│   └── GMRTC_S1234_Experiment.py           # 综合实验脚本
├── GMRA_q.py            # 基础GMRA (基于质量)算法实现
├── NSGA2_S1234.py       # 包含所有任务结构的NSGA-II算法
├── Greedy_S1234.py      # 包含所有任务结构的贪心算法
├── plot_graph.py        # 结果可视化脚本
└── requirements.txt     # 项目依赖
## 安装说明

### 环境要求

- Python 3.8+
- 依赖包（通过requirements.txt安装）

### 安装步骤

1. 克隆或下载项目代码到本地

2. 安装项目依赖：

```bash
pip install -r requirements.txt
```

3. **特别注意**：Gurobi优化器需要单独安装并获取许可证
   - 访问 [Gurobi官方网站](https://www.gurobi.com/) 下载并安装Gurobi
   - 申请学术许可证（学生和教师可免费申请）或商业许可证
   - 按照Gurobi文档激活许可证

## 使用方法

### 基本用法

1. **准备数据**：
   - 资质矩阵 (Q1)：代理对不同任务的能力水平
   - 时间矩阵 (Q2)：代理完成不同任务所需的时间
   - 任务需求向量 (L)：每个任务需要的资源量
   - 代理能力向量 (La)：每个代理的最大工作负载

2. **配置任务结构**：
   - 并行任务列表 (parallel_subtasks)
   - 串行任务列表 (sequential_subtasks)
   - 选择任务列表 (selective_subtasks)
   - 循环任务列表 (loop_subtasks)
   - 选择概率 (P)：每个选择任务被选中的概率
   - 循环次数 (cycle_time)：循环结构的执行次数

3. **运行算法**：

```python
import GMRATC.GMRATC_S1234 as S1234
import numpy as np

# 加载数据
Q1 = np.load('Q1.npy')
Q2 = np.load('Q2.npy')
L = [10] * 30
La = [10, 20, 15, 10, 15, 10, 20, 20, 15, 30, 15, 10, 15, 10, 25, 20, 30, 10, 20, 10, 15, 20, 15, 25, 10, 10, 10, 25, 10, 20]

# 配置任务结构和参数
t = 2500  # 时间约束
q = 0.5  # 资质阈值
P = [0.3, 0.3, 0.4]  # 选择概率
cycle_time = 2  # 循环次数
parallel_subtasks = [2, 3, 4]
selective_subtasks = [6, 7, 8]
loop_subtasks = [10, 11, 12, 13]
sequential_subtasks = [j for j in range(30) if j not in (parallel_subtasks + selective_subtasks + loop_subtasks)]

# 创建算法实例并求解
GMRATC = S1234.GMRA(Q1, Q2, L, La, t, q, P, cycle_time, parallel_subtasks, sequential_subtasks, selective_subtasks, loop_subtasks)
T, objective_value, completion_time, solution_time = GMRATC.GMRA_solve()

print(f"目标函数值: {objective_value}")
print(f"完成时间: {completion_time}")
print(f"求解时间(ms): {solution_time}")
```

### 运行实验

项目包含多个实验脚本，可以运行这些脚本来进行算法比较和分析：

```bash
python experiments/GMRATC_TimeConstraint_Experiment.py
```

### 结果可视化

使用plot_graph.py脚本可以可视化不同算法的性能比较：

```bash
python plot_graph.py
```

## 算法比较

项目实现了三种算法，可以根据具体需求选择：

| 算法 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| GMRATC | 求解精确，最优解保证 | 计算复杂度高，大规模问题可能较慢 | 小规模问题，需要精确解的场景 |
| NSGA-II | 能够处理多目标优化，计算效率较高 | 不保证全局最优 | 大规模问题，需要平衡多个目标 |
| Greedy | 计算速度最快 | 可能陷入局部最优 | 快速求解，对解质量要求不太高的场景 |

## 输入参数说明

- **Q1**: 资质矩阵，形状为(m,n)，表示m个代理对n个任务的能力水平
- **Q2**: 时间矩阵，形状为(m,n)，表示m个代理完成n个任务所需的时间
- **L**: 任务需求向量，长度为n，表示每个任务需要的资源量
- **La**: 代理能力向量，长度为m，表示每个代理的最大工作负载
- **t**: 时间约束，整个任务系统的最大完成时间
- **q**: 资质阈值，代理执行任务所需的最低能力水平
- **P**: 选择概率向量，表示每个选择任务被选中的概率
- **cycle_time**: 循环结构的执行次数
- **parallel_subtasks/sequential_subtasks/selective_subtasks/loop_subtasks**: 不同类型任务的索引列表

## 输出结果说明

- **T**: 资源分配矩阵，形状为(m,n)，表示每个代理分配给每个任务的资源量
- **objective_value**: 目标函数值，表示任务完成的总质量
- **completion_time**: 计算得到的任务完成时间
- **solution_time**: 算法求解时间（毫秒）

## 注意事项

1. 确保已正确安装Gurobi并获取有效的许可证
2. 大规模问题可能需要较长的求解时间，考虑使用NSGA-II或Greedy算法
3. 时间约束(t)应设置为合理值，过紧的约束可能导致无解
4. 数据文件（如Q1.npy, Q2.npy）需要预先准备

## 许可证

[MIT License](https://opensource.org/licenses/MIT)

## 开发者

欧阳利鑫

## 联系信息

如有任何问题或建议，请联系项目维护者。