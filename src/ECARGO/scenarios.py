# ================ 详细中文说明（2026-11-20，仅注释） ================
# 文件：ECARGO/scenarios.py
# 职责：图 7 固定输入、图 8 随机输入和原 legacy 演示的独立定义。
# 输入：paper_parameters.json、原 30×30 NPY、profile、seed 和服务数 m。
# 输出：统一 instance 字典、构造参数元组、完成时间及基准分配。
# 求解器：仅 set_baseline_time 调用 GMRA_q/Gurobi；输入生成和时间评价不求解。
# 随机与场景：保留原分布和全局 RNG 调用；不裁剪无效时间、不重采样失败组。
# 说明：本轮只更正/增加#注释；完整目录、接口和运行命令见项目文件完整说明.md。
"""论文图 7 和图 8 的独立输入定义；两者调用同一个 S1234 数学模型。"""
import json
import random

import numpy as np

from ECARGO.runtime import CONFIG_DIR, DATA_DIR, validate_inputs

PARAMETERS = json.loads((CONFIG_DIR / "paper_parameters.json").read_text(encoding="utf-8"))
FIGURE8 = PARAMETERS["figure8"]
NSGA_SEARCH = json.loads((CONFIG_DIR / "nsga2_search_parameters.json").read_text(encoding="utf-8"))


# --- apply_bearing_profile ---
# 复制原时间矩阵，仅在 paper 模式应用已核实覆盖并返回变化列表。
# 参数 Q2：m×n 单位资源耗时矩阵，要求正且有限。
# 参数 profile：paper 应用已记录论文覆盖；original 保留原数值。
# 返回/副作用：(复制后的 Q2,实际覆盖记录列表)。
def apply_bearing_profile(Q2, profile):
    result = np.array(Q2, copy=True)
    changes = []
    if profile == "paper":
        for item in PARAMETERS["bearing_time_overrides"]:
            i, j = item["i"], item["j"]
            if result[i, j] != item["after"]:
                changes.append(dict(item, actual_before=float(result[i, j])))
                result[i, j] = item["after"]
    return result, changes


# --- figure7 ---
# 读取固定 30×30 原 NPY，建立图 7 的 ST16/ST17 并行场景及容量覆盖记录。
# 参数 profile：paper 应用已记录论文覆盖；original 保留原数值。
# 返回/副作用：包含固定模型数据、结构和覆盖记录的 instance 字典。
def figure7(profile="paper"):
    # 原始 NPY 不变；仅在内存中对齐论文已列出的三项容量。
    Q1 = np.load(DATA_DIR / "Q1.npy")
    Q2 = np.load(DATA_DIR / "Q2.npy")
    La = list(PARAMETERS["original_La"])
    changes = []
    if profile == "paper":
        for item in PARAMETERS["figure7_capacity_overrides"]:
            La[item["i"]] = item["after"]
            changes.append(dict(item))
    result = dict(Q1=Q1, Q2=Q2, L=[10] * 30, La=La, **PARAMETERS["figure7"],
                  scenario="figure7", profile=profile, input_changes=changes,
                  source="论文 Figure 7、Table 2；与图 8 的随机比较问题分开。")
    validate_scenario(result)
    return result


# --- legacy_scenario ---
# 保留原 30×30 四结构演示输入，明确区别于论文图 7 和图 8。
# 返回/副作用：原演示的 instance 字典。
def legacy_scenario():
    """保留修复前的 30×30 四结构演示输入，不能标为论文图 7 或图 8。"""
    J1, J3, J4 = [2, 3, 4], [6, 7, 8], [10, 11, 12, 13]
    return dict(Q1=np.load(DATA_DIR / "Q1.npy"), Q2=np.load(DATA_DIR / "Q2.npy"),
                L=[10] * 30, La=list(PARAMETERS["original_La"]), t=2000, q=0.5,
                P=[0.3, 0.3, 0.4], cycle_time=2, parallel_subtasks=J1,
                sequential_subtasks=[j for j in range(30) if j not in J1 + J3 + J4],
                selective_subtasks=J3, loop_subtasks=J4, scenario="legacy",
                profile="original", input_changes=[])


# --- seed_random ---
# 用户给出 seed 时同时设置 NumPy/Python 全局种子；None 时不重置随机流。
# 参数 seed：随机种子；未指定时按相应入口的随机策略生成或保持。
# 返回/副作用：None；可能重置全局随机状态。
def seed_random(seed):
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)


# --- random_instance ---
# 按原调用顺序和分布创建图 8 输入；需求范围为空时报告失败，不重采样。
# 参数 m：服务行数；图8限制在8—30。
# 参数 profile：paper 应用已记录论文覆盖；original 保留原数值。
# 参数 probability_count：随机选择概率分量数，图 8 默认 2，统计原输入为 10。
# 返回/副作用：t 暂为 None 的随机 instance 字典。
def random_instance(m, *, profile="paper", probability_count=2):
    """保留原随机分布与调用顺序；概率数默认对应图 8 的两个选择任务。"""
    n = FIGURE8["n"]
    # 原质量分布为 (标准正态+7)/10，越出 (0,1) 的格按原规则替换。
    Q1 = (np.random.randn(m, n) + 7) / 10
    for i in range(m):
        for j in range(n):
            if Q1[i, j] <= 0 or Q1[i, j] >= 1:
                Q1[i, j] = random.uniform(0, 1)
    # 时间矩阵=10×质量+独立正态噪声；不擅自把负时间裁剪为正。
    Q2 = Q1 * 10 + np.random.randn(m, n)
    La = np.random.randint(low=2, high=10, size=m, dtype="int")
    # NumPy 原调用对正浮点 high 截断；显式 int 保持数值边界不变。
    # 原 NumPy 正浮点上界会截断；显式 int 保留原需求区间语义。
    upper = int(np.sum(La) / n)
    if upper <= 1:
        raise ValueError("原需求生成区间为空；请记录该失败实例，不自动改变容量或需求。")
    # randint 的 high 不包含端点；每个任务独立生成整数需求。
    L = np.random.randint(low=1, high=upper, size=n, dtype="int")
    P = np.random.randint(low=1, high=10, size=probability_count, dtype="int")
    P = P / np.sum(P)
    cycle_time = random.randint(1, 5)
    return dict(Q1=Q1, Q2=Q2, L=L, La=La, t=None, q=FIGURE8["q"], P=P,
                cycle_time=cycle_time,
                **{key: list(FIGURE8[key]) for key in
                   ("parallel_subtasks", "sequential_subtasks", "selective_subtasks", "loop_subtasks")},
                scenario="figure8", profile=profile, input_changes=[],
                demand_high_exclusive=upper)


# --- validate_scenario ---
# 调用公共数值/分组检查，再要求循环次数为正整数。
# 参数 instance：统一模型输入字典；包含 Q1/Q2/L/La/t/q/P/结构/循环次数。
# 返回/副作用：None；不合法时 ValueError。
def validate_scenario(instance):
    validate_inputs(instance["Q1"], instance["L"], instance["La"], instance["q"],
                    Q2=instance["Q2"], t=instance["t"], P=instance["P"],
                    structures=[instance[key] for key in
                                ("parallel_subtasks", "sequential_subtasks", "selective_subtasks", "loop_subtasks")])
    c = instance["cycle_time"]
    if c < 1 or int(c) != c:
        raise ValueError("循环次数必须是正整数。")


# --- model_arguments ---
# 按通用 S1234 构造函数的十二项固定顺序导出 instance 参数。
# 参数 instance：统一模型输入字典；包含 Q1/Q2/L/La/t/q/P/结构/循环次数。
# 返回/副作用：十二项位置参数元组，顺序不可混用。
def model_arguments(instance):
    return tuple(instance[key] for key in
                 ("Q1", "Q2", "L", "La", "t", "q", "P", "cycle_time",
                  "parallel_subtasks", "sequential_subtasks", "selective_subtasks", "loop_subtasks"))


# --- total_time ---
# 返回四结构总完成时间标量；并行取最大，选择取期望，循环乘次数。
# 参数 T：m×n 资源分配矩阵，元素表示原子工作量数量。
# 参数 instance：统一模型输入字典；包含 Q1/Q2/L/La/t/q/P/结构/循环次数。
# 返回/副作用：float，单位与输入 Q2 相同。
def total_time(T, instance):
    # 与原实验的公式相同：并行取最长，其他三种结构的耗时相加。
    Q2 = instance["Q2"]
    J1, J2, J3, J4 = (instance[key] for key in
                       ("parallel_subtasks", "sequential_subtasks", "selective_subtasks", "loop_subtasks"))
    result = 0
    if J1:
        result += np.max(np.sum(Q2[:, J1] * T[:, J1], axis=0))
    if J2:
        result += np.sum(Q2[:, J2] * T[:, J2])
    if J3:
        result += np.sum(np.sum(Q2[:, J3] * T[:, J3], axis=0) * instance["P"])
    if J4:
        result += np.sum(Q2[:, J4] * T[:, J4]) * instance["cycle_time"]
    return float(result)


# --- set_baseline_time ---
# 用无时间约束 GMRA_q/Gurobi 获得基准分配，再把其完成时间写入 instance.t。
# 参数 instance：统一模型输入字典；包含 Q1/Q2/L/La/t/q/P/结构/循环次数。
# 参数 msg：是否显示 Gurobi 求解日志。
# 返回/副作用：基准 T；同时修改 instance['t']，其余输入不变。
def set_baseline_time(instance, *, msg=True):
    import pulp
    from ECARGO.solvers.exact.gmra_quality import GMRA
    validate_scenario(instance)
    T, _, _ = GMRA(instance["Q1"], instance["L"], instance["La"], instance["q"]).GMRA_solve(
        solver=pulp.GUROBI(msg=msg))
    # 图 8 上限由质量基准分配推导，不能随算法不同而重新改 t。
    instance["t"] = total_time(T, instance)
    return T


# --- nsga_parameters ---
# 模型 profile 与 NSGA-II 搜索概率分开：论文原文记录保持不变，运行概率按用户配置。
def nsga_parameters(profile):
    if profile not in ("paper", "original"):
        raise ValueError("profile 必须为 paper 或 original。")
    return dict(pop_size=FIGURE8["pop_size"], generations=FIGURE8["generations"],
                crossover_rate=NSGA_SEARCH["crossover_rate"], mutation_rate=NSGA_SEARCH["mutation_rate"])
