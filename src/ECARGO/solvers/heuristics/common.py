# ================ 详细中文说明（2026-11-20，仅注释） ================
# 文件：ECARGO/s1234_heuristics.py
# 职责：GA/PSO 共用整数容量匹配解码、原质量目标评价与约束排序。
# 输入：模型数据、原子需求展开后的服务/顺序随机键。
# 输出：解码矩阵、排序键、搜索统计及有效结果；失败抛出 SearchFailure。
# 求解器：不调用求解器；容量增广路径不是最优整数规划求解。
# 随机与场景：每个原子单位独立编码；优先可行，再优化质量，同质量时偏好较短完成时间。
# 说明：本轮只更正/增加#注释；完整目录、接口和运行命令见项目文件完整说明.md。
"""GA/PSO 共用的整数分配解码和原 S1234 模型评价，不调用求解器。"""
from collections import deque
import json
from time import perf_counter

import numpy as np

from ECARGO.runtime import CONFIG_DIR, SearchFailure, allocation_issues
from ECARGO.scenarios import total_time, validate_scenario

HEURISTIC_PARAMETERS = json.loads(
    (CONFIG_DIR / "heuristic_parameters.json").read_text(encoding="utf-8"))


# --- ga_parameters ---
# 从新增参数文件提取 GA 构造参数，排除仅作说明的文字字段。
# 返回/副作用：GA 参数字典。
def ga_parameters():
    return {key: value for key, value in HEURISTIC_PARAMETERS["ga"].items()
            if key != "mutation_definition"}


# --- pso_parameters ---
# 从新增参数文件提取 PSO 构造参数，排除边界处理说明字段。
# 返回/副作用：PSO 参数字典。
def pso_parameters():
    return {key: value for key, value in HEURISTIC_PARAMETERS["pso"].items()
            if key != "boundary"}


# 类 S1234Search：共用解码和原目标/约束规则；其本身没有单独迭代搜索。
class S1234Search:
    """优化与 Gurobi 相同的质量目标；时间是硬约束，不增加目标权重。"""

    # --- S1234Search.__init__ ---
    # 保存构造参数并建立本对象需要的状态；构造本身不等于完成一次求解。
    # 参数 Q1：m×n 单位质量/资质矩阵。
    # 参数 Q2：m×n 单位资源耗时矩阵，要求正且有限。
    # 参数 L：n 项整数任务需求，约束 T 的列和。
    # 参数 La：m 项整数服务容量，限制 T 的行和。
    # 参数 t：任务完成时间上限，单位与时间矩阵相同。
    # 参数 q：最低质量门槛；现有模型允许 Q=q。
    # 参数 P：与选择任务列表顺序对应的概率向量。
    # 参数 cycle_time：循环执行次数，正整数。
    # 参数 parallel_subtasks：并行任务的 0-based 列索引。
    # 参数 sequential_subtasks：串行任务的 0-based 列索引。
    # 参数 selective_subtasks：选择任务的 0-based 列索引，顺序对应 P。
    # 参数 loop_subtasks：循环任务的 0-based 列索引。
    # 参数 seed：随机种子；未指定时按相应入口的随机策略生成或保持。
    # 返回/副作用：不返回计算解；状态保存在对象属性。
    def __init__(self, Q1, Q2, L, La, t, q, P, cycle_time, parallel_subtasks,
                 sequential_subtasks, selective_subtasks, loop_subtasks, *, seed=None):
        self.instance = dict(Q1=np.asarray(Q1, dtype=float), Q2=np.asarray(Q2, dtype=float),
                             L=np.asarray(L), La=np.asarray(La), t=t, q=q,
                             P=np.asarray(P, dtype=float), cycle_time=cycle_time,
                             parallel_subtasks=list(parallel_subtasks),
                             sequential_subtasks=list(sequential_subtasks),
                             selective_subtasks=list(selective_subtasks),
                             loop_subtasks=list(loop_subtasks))
        validate_scenario(self.instance)
        if t is None:
            raise ValueError("GA/PSO 需要给定原模型的时间上限 t。")
        self.Q1, self.Q2 = self.instance["Q1"], self.instance["Q2"]
        self.L, self.La = np.asarray(L, dtype=int), np.asarray(La, dtype=int)
        self.m, self.n = self.Q1.shape
        self.J = list(parallel_subtasks) + list(sequential_subtasks) + list(loop_subtasks)
        if not parallel_subtasks or not self.J:
            raise ValueError("与原 S1234 一致：并行集合和非选择集合必须非空。")
        # 非选择列的质量系数为 Q1/|J|，选择列为 Q1×对应概率。
        self.weights = np.zeros(self.n)
        self.weights[self.J] = 1 / len(self.J)
        self.weights[list(selective_subtasks)] = np.asarray(P)
        self.eligible = self.Q1 >= q
        # 每个需求单位独立编码，允许同一任务在多个服务之间作任意整数拆分。
        # L[j] 个原子单位各自选服务，能表示同一任务的任意整数分配拆分。
        self.units = np.repeat(np.arange(self.n), self.L)
        self.unit_count = len(self.units)
        self.dimension = max(1, self.unit_count * (self.m + 1))
        self.unit_indices = [np.flatnonzero(self.units == j) for j in range(self.n)]
        self.seed = int(np.random.SeedSequence().generate_state(1)[0]) if seed is None else int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.best_solution = None
        self.assignment = None
        self.history = []
        self.evaluations = 0
        self.solution_time_ms = None

    # --- S1234Search.decode ---
    # 将每个原子单位的随机键解码为整数 T，用增广路径满足资格和容量匹配。
    # 参数 keys：每个原子单位的服务优先键与顺序键。
    # 返回/副作用：m×n 整数 T；容量/资格不够时可能有需求缺口，后续必须校验。
    def decode(self, keys):
        """整数容量匹配；增广路径只修复分配，不利用已知最优解或更改输入。"""
        T = np.zeros((self.m, self.n), dtype=int)
        if not self.unit_count:
            return T
        keys = np.asarray(keys).reshape(self.unit_count, self.m + 1)
        # 按每个单位的服务键从大到小排序；stable 固定并列键的确定性。
        orders = np.argsort(-keys[:, :self.m], axis=1, kind="stable")
        task_orders = []
        for j, indices in enumerate(self.unit_indices):
            scores = keys[indices, :self.m].mean(axis=0) if len(indices) else np.zeros(self.m)
            task_orders.append([int(i) for i in np.argsort(-scores, kind="stable")
                                if self.eligible[i, j]])
        used = np.zeros(self.m, dtype=int)
        for unit in np.argsort(keys[:, -1], kind="stable"):
            j = int(self.units[unit])
            preferred = [int(i) for i in orders[unit] if self.eligible[i, j]]
            available = next((i for i in preferred if used[i] < self.La[i]), None)
            if available is not None:
                T[available, j] += 1
                used[available] += 1
                continue
            # 满容量服务可把原有任务转移出去，避免简单顺序分配造成假失败。
            # 寻找任务→合格服务→原任务的交替增广路径，释放被占满服务的容量。
            queue = deque([j])
            parent_task, parent_service = {j: None}, {}
            end = None
            while queue and end is None:
                task = queue.popleft()
                for service in preferred if task == j else task_orders[task]:
                    if service in parent_service:
                        continue
                    parent_service[service] = task
                    if used[service] < self.La[service]:
                        end = service
                        break
                    for old_task in np.flatnonzero(T[service] > 0):
                        old_task = int(old_task)
                        if old_task not in parent_task:
                            parent_task[old_task] = service
                            queue.append(old_task)
            if end is not None:
                # 增广仅在末端有余量服务增加总占用，中间服务通过转移保持行和。
                used[end] += 1
                service = end
                while True:
                    task = parent_service[service]
                    T[service, task] += 1
                    if task == j:
                        break
                    previous = parent_task[task]
                    T[previous, task] -= 1
                    service = previous
        return T

    # --- S1234Search.objective ---
    # 计算原 S1234 质量目标，时间和循环次数不额外进入质量权重。
    # 参数 T：m×n 资源分配矩阵，元素表示原子工作量数量。
    # 返回/副作用：float 原质量目标。
    def objective(self, T):
        # 等同 GMRA_solve 的非选择平均质量 + 选择分支期望质量。
        return float(np.sum(self.Q1 * T * self.weights))

    # --- S1234Search.evaluate ---
    # 计算本算法使用的目标或约束优先排序信息，不把不合格矩阵当成有效结果。
    # 参数 keys：每个原子单位的服务优先键与顺序键。
    # 返回/副作用：(约束优先排序键,T,质量,完成时间)。
    def evaluate(self, keys):
        T = self.decode(keys)
        value = self.objective(T)
        completion = total_time(T, self.instance)
        issues = allocation_issues(T, self.Q1, self.L, self.La, self.instance["q"],
                                   completion, self.instance["t"])
        # 归一化需求缺口只帮助不可行候选排序，不作为最终质量目标的一部分。
        deficit = float(np.abs(T.sum(axis=0) - self.L).sum()) / max(1, int(self.L.sum()))
        overtime = max(0.0, completion - self.instance["t"]) / max(1.0, self.instance["t"])
        # 可行解优先；可行区域内只最大化原质量目标，时间仅用于质量相同时打破平局。
        # 字典序最小化：可行优先、违规程度、负质量、完成时间；可行区间质量优先。
        rank = (int(bool(issues)), deficit + overtime if issues else 0.0, -value, completion)
        self.evaluations += 1
        return rank, T, value, completion

    # --- S1234Search.record ---
    # 保存当前历史最佳的可行性、质量、完成时间和评价次数。
    # 参数 iteration：当前代/迭代编号，0 表示初始种群。
    # 参数 candidate：评价返回的 (排序键,T,质量,完成时间)。
    # 返回/副作用：None；追加 self.history。
    def record(self, iteration, candidate):
        rank, _, value, completion = candidate
        self.history.append(dict(iteration=iteration, feasible=rank[0] == 0,
                                 objective=value, completion_time=completion,
                                 violation=rank[1], evaluations=self.evaluations))

    # --- S1234Search.finish ---
    # 最终再次校验全部约束，保存最佳矩阵和毫秒耗时；没有可行解则抛 SearchFailure。
    # 参数 candidate：评价返回的 (排序键,T,质量,完成时间)。
    # 参数 start：perf_counter 搜索开始时间。
    # 返回/副作用：(T,质量目标,浮点毫秒)，或 SearchFailure。
    def finish(self, candidate, start):
        rank, T, value, completion = candidate
        self.assignment = T.copy()
        self.completion_time = completion
        issues = allocation_issues(T, self.Q1, self.L, self.La, self.instance["q"],
                                   completion, self.instance["t"])
        self.solution_time_ms = (perf_counter() - start) * 1000
        if rank[0] or issues:
            raise SearchFailure(f"{type(self).__name__} 在给定预算内未找到可行解：" + "；".join(issues))
        self.best_solution = T.copy()
        return self.best_solution, value, self.solution_time_ms

    # --- S1234Search.search_record ---
    # 返回种子、编码维数、评价次数、耗时和迭代历史，供 JSON 保存。
    # 返回/副作用：可序列化的搜索统计字典。
    def search_record(self):
        return dict(seed=self.seed, dimension=self.dimension, evaluations=self.evaluations,
                    solution_time_ms=self.solution_time_ms, history=self.history)
