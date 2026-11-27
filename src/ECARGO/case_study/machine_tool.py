# ================ 详细中文说明（2026-11-20，仅注释） ================
# 文件：ECARGO/case_study/machine_tool.py
# 职责：独立制式机床案例：带标签 CSV 输入、单独模型和六项返回接口。
# 输入：包内质量与时间 CSV，10×10，当前示例并行 Task2/3/4，其余串行。
# 输出：(T,质量,完成时间,毫秒,求解器名称,状态)，以及带标签的 SCOS1234_T.csv。
# 求解器：优先 Gurobi，原案例保留 CBC/CPLEX 回退策略。
# 随机与场景：固定 CSV 输入；与论文图 7/8 的通用入口不同，不能混用返回值。
# 说明：本轮只更正/增加#注释；完整目录、接口和运行命令见项目文件完整说明.md。
# 文件用途：面向 10 个机床服务、10 个任务的案例求解入口，读取包内 CSV 并保存分配结果。
# 与 GMRATC 目录的同名文件相比，此版本增加维度/概率检查、空并行结构处理和求解器回退。
# 返回 (矩阵, 质量, 完成时间, 求解毫秒数, 求解器名称, 状态)；当前示例使用并行和串行两种结构。
from pathlib import Path
import argparse
import warnings

import numpy as np
import pandas as pd
import pulp

from ECARGO.runtime import OUTPUT_DIR, RESOURCE_DIR


BASE_DIR = RESOURCE_DIR / "case_study"
QUALITY_CSV = BASE_DIR / "quality_scores.csv"
TIME_CSV = BASE_DIR / "processing_times.csv"
RESULT_CSV = OUTPUT_DIR / "case_study" / "SCOS1234_T.csv"


# 类 GMRA：保存此文件的模型数据及方法。
class GMRA:
    # 用途：将容量、时间等输入规范为数组/数值，复制任务集合并调用基本输入检查。
    # --- GMRA.__init__ ---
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
    # 返回/副作用：不返回计算解；状态保存在对象属性。
    def __init__(
        self,
        Q1,
        Q2,
        L,
        La,
        t,
        q,
        P,
        cycle_time,
        parallel_subtasks,
        sequential_subtasks,
        selective_subtasks,
        loop_subtasks,
    ):
        self.Q1 = Q1
        self.Q2 = Q2
        self.L = np.asarray(L, dtype=float)
        self.La = np.asarray(La, dtype=float)
        self.t = float(t)
        self.q = float(q)
        self.m, self.n = Q1.shape
        self.J1 = list(parallel_subtasks)
        self.J2 = list(sequential_subtasks)
        self.J3 = list(selective_subtasks)
        self.J4 = list(loop_subtasks)
        self.c = float(cycle_time)
        self.P = np.asarray(P, dtype=float)
        self._validate_inputs()

    # 用途：检查两个矩阵形状、L/La 长度、选择概率长度与概率总和；并非所有索引/数值范围都在此检查。
    # --- GMRA._validate_inputs ---
    # 检查案例矩阵形状、需求/容量长度与选择概率；不覆盖全部原模型约束。
    # 返回/副作用：本函数职责中说明的结果或对象状态。
    def _validate_inputs(self):
        if self.Q2.shape != self.Q1.shape:
            raise ValueError(f"Q1 shape {self.Q1.shape} does not match Q2 shape {self.Q2.shape}.")
        if len(self.L) != self.n:
            raise ValueError(f"L length {len(self.L)} does not match task count {self.n}.")
        if len(self.La) != self.m:
            raise ValueError(f"La length {len(self.La)} does not match service count {self.m}.")
        if len(self.P) != len(self.J3):
            raise ValueError("P length must match the number of selective subtasks.")
        if len(self.P) and not np.isclose(np.sum(self.P), 1.0):
            raise ValueError("Selection probabilities P must sum to 1.")

    # 用途：返回每条并行路径加公共串行/选择/循环耗时的数组；无并行任务时仍保留一条公共路径。
    # --- GMRA.calculate_total_time ---
    # 按并行最长、串行累加、选择概率及循环次数计算资源加权任务完成时间。
    # 参数 T：m×n 资源分配矩阵，元素表示原子工作量数量。
    # 返回/副作用：各并行路径时间数组；调用方取max。
    def calculate_total_time(self, T):
        total_time = np.zeros(len(self.J1) if self.J1 else 1)

        for path_index, task_index in enumerate(self.J1):
            total_time[path_index] += np.sum(self.Q2[:, task_index] * T[:, task_index])

        if self.J2:
            total_time += np.sum(self.Q2[:, self.J2] * T[:, self.J2])

        if self.J3:
            selective_time = np.sum(np.sum(self.Q2[:, self.J3] * T[:, self.J3], axis=0) * self.P)
            total_time += selective_time

        if self.J4:
            loop_time = np.sum(self.Q2[:, self.J4] * T[:, self.J4]) * self.c
            total_time += loop_time

        return total_time

    # 用途：构建四结构质量最大化整数规划，求解后确认 Optimal 并按服务/任务位置提取矩阵。
    # --- GMRA.GMRA_solve ---
    # 建立非负整数资源分配模型、调用所选求解器、验证并提取二维决策矩阵。
    # 返回/副作用：具体元组及秒/毫秒单位见文件头；只有校验通过的结果才输出。
    def GMRA_solve(self):
        magent = range(self.m)
        nrole = range(self.n)

        problem = pulp.LpProblem("GMRATC_S1234_Case_Study", sense=pulp.LpMaximize)
        x_ij = pulp.LpVariable.dicts("x_ij", (magent, nrole), cat="Integer", lowBound=0)

        # 案例同样以非选择平均累计质量+选择期望质量为目标。
        base_tasks = self.J1 + self.J2 + self.J4
        if not base_tasks and not self.J3:
            raise ValueError("At least one task structure set must be non-empty.")

        objective_terms = []
        if base_tasks:
            objective_terms.append(
                pulp.lpSum(
                    pulp.lpSum(self.Q1[i, j] * x_ij[i][j] for i in magent)
                    for j in base_tasks
                )
                / len(base_tasks)
            )
        if self.J3:
            objective_terms.append(
                pulp.lpSum(
                    pulp.lpSum(self.Q1[i, j3] * x_ij[i][j3] for i in magent) * self.P[p_index]
                    for p_index, j3 in enumerate(self.J3)
                )
            )
        problem += pulp.lpSum(objective_terms)

        # 有并行任务时逐分支加约束；else 专门为无并行任务的公共结构补上总时间约束。
        if self.J1:
            for j1 in self.J1:
                problem += (
                    pulp.lpSum(self.Q2[i, j1] * x_ij[i][j1] for i in magent)
                    + pulp.lpSum(
                        pulp.lpSum(self.Q2[i, j2] * x_ij[i][j2] for i in magent)
                        for j2 in self.J2
                    )
                    + pulp.lpSum(
                        pulp.lpSum(self.Q2[i, j3] * x_ij[i][j3] for i in magent) * self.P[p_index]
                        for p_index, j3 in enumerate(self.J3)
                    )
                    + pulp.lpSum(
                        pulp.lpSum(self.Q2[i, j4] * x_ij[i][j4] for i in magent)
                        for j4 in self.J4
                    )
                    * self.c
                    <= self.t
                )
        else:
            problem += (
                pulp.lpSum(
                    pulp.lpSum(self.Q2[i, j2] * x_ij[i][j2] for i in magent)
                    for j2 in self.J2
                )
                + pulp.lpSum(
                    pulp.lpSum(self.Q2[i, j3] * x_ij[i][j3] for i in magent) * self.P[p_index]
                    for p_index, j3 in enumerate(self.J3)
                )
                + pulp.lpSum(
                    pulp.lpSum(self.Q2[i, j4] * x_ij[i][j4] for i in magent)
                    for j4 in self.J4
                )
                * self.c
                <= self.t
            )

        for j in nrole:
            problem += pulp.lpSum(x_ij[i][j] for i in magent) == self.L[j]

        for i in magent:
            problem += pulp.lpSum(x_ij[i][j] for j in nrole) <= self.La[i]
            for j in nrole:
                problem += self.Q1[i, j] * x_ij[i][j] >= self.q * x_ij[i][j]

        solver_name = self._solve(problem)
        # 仅接受 Optimal 状态，避免把不可行或未完成求解的变量值当成有效结果。
        status = pulp.LpStatus[problem.status]
        if status != "Optimal":
            raise RuntimeError(f"Solver returned status {status}.")

        T = np.zeros((self.m, self.n))
        for i in magent:
            for j in nrole:
                value = x_ij[i][j].varValue
                if value is None:
                    raise RuntimeError(f"Missing decision value for service {i}, task {j}.")
                T[i, j] = value

        completion_time = max(self.calculate_total_time(T))
        solution_time = int(round(problem.solutionTime * 1000))
        # 案例接口有六项输出，包含 solver_name 与 status，不能按通用版本的四项接口直接解包。
        return T, pulp.value(problem.objective), completion_time, solution_time, solver_name, status

    # 用途：优先尝试 Gurobi，失败或不可用时依次尝试 CBC、CPLEX，均不可用则报错。
    # --- GMRA._solve ---
    # 保留案例原求解器尝试顺序；优先 Gurobi，然后 CBC、CPLEX。
    # 参数 problem：待求解的模型/GMRA 对象，依所在函数而定。
    # 返回/副作用：本函数职责中说明的结果或对象状态。
    @staticmethod
    def _solve(problem):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                gurobi = pulp.GUROBI(msg=False)
                if gurobi.available():
                    problem.solve(gurobi)
                    return "GUROBI"
        except Exception:
            pass

        cbc = pulp.PULP_CBC_CMD(msg=False)
        if cbc.available():
            problem.solve(cbc)
            return "PULP_CBC_CMD"

        cplex = pulp.CPLEX_CMD(msg=False)
        if cplex.available():
            problem.solve(cplex)
            return "CPLEX_CMD"

        raise RuntimeError("No available PuLP solver found.")


# 用途：读取带行标签 CSV、删除全空列，按指定服务/任务标签对齐并拒绝对齐后的缺失值。
# --- read_matrix_csv ---
# 读取有行列标签的 CSV，去掉全空列、按标签对齐并拒绝缺失值。
# 参数 path：输入/输出文件或目录 Path。
# 参数 index：目标服务行标签，None 保持原标签。
# 参数 columns：目标任务列标签，None 保持原标签。
# 返回/副作用：标签对齐后的 pandas.DataFrame。
def read_matrix_csv(path, index=None, columns=None):
    matrix = pd.read_csv(path, index_col=0)
    matrix = matrix.dropna(axis=1, how="all")
    if index is not None or columns is not None:
        matrix = matrix.reindex(index=index, columns=columns)
    if matrix.isna().any().any():
        raise ValueError(f"{path.name} contains missing values after alignment.")
    return matrix


# 用途：保留服务与任务标签，按两位小数打印 DataFrame。
# --- print_matrix ---
# 保留 DataFrame 标签打印矩阵，不影响求解用的原数值。
# 参数 name：显示标题或案例输出类别名。
# 参数 matrix：待展示的标签矩阵。
# 返回/副作用：None；仅控制台输出。
def print_matrix(name, matrix):
    print(f"{name} =")
    print(matrix.round(2).to_string())


# 当前案例入口：10 个服务、10 个任务，每任务需求 10；t=580，q=0.5，仅包含并行和串行。
# 直接运行入口：仅在作为脚本执行时触发；被其他模块导入不会自动跑实验。
# 入口行为：读取包内案例输入并保存分配矩阵。
def main(argv=None, *, default_output=RESULT_CSV):
    parser = argparse.ArgumentParser(description="求解制式机床服务组合案例。")
    parser.add_argument("--output", type=Path, default=default_output, help="分配矩阵 CSV 的输出路径。")
    output = parser.parse_args(argv).output.expanduser().resolve()
    Q1_df = read_matrix_csv(QUALITY_CSV)
    Q2_df = read_matrix_csv(TIME_CSV, index=Q1_df.index, columns=Q1_df.columns)

    Q1 = Q1_df.to_numpy(dtype=float)
    Q2 = Q2_df.to_numpy(dtype=float)

    L = [10] * 10
    La = [10, 20, 5, 5, 15, 10, 20, 20, 15, 10]
    t = 580
    q = 0.5
    P = []
    cycle_time = 1

    # 0-based 的 [1,2,3] 对应 CSV 的 Task2、Task3、Task4；其余七个任务作为串行公共部分。
    parallel_subtasks = [1, 2, 3]
    selective_subtasks = []
    loop_subtasks = []
    sequential_subtasks = [
        j for j in range(Q1.shape[1])
        if j not in set(parallel_subtasks + selective_subtasks + loop_subtasks)
    ]

    print("Case setup:")
    print(f"L = {L}")
    print(f"La = {La}")
    print(f"t = {t}")
    print(f"q = {q}")
    print(f"P = {P}")
    print(f"cycle_time = {cycle_time}")
    print(f"parallel_subtasks(0-based) = {parallel_subtasks}")
    print(f"sequential_subtasks(0-based) = {sequential_subtasks}")
    print(f"selective_subtasks(0-based) = {selective_subtasks}")
    print(f"loop_subtasks(0-based) = {loop_subtasks}")

    GRA_Problem = GMRA(
        Q1,
        Q2,
        L,
        La,
        t,
        q,
        P,
        cycle_time,
        parallel_subtasks,
        sequential_subtasks,
        selective_subtasks,
        loop_subtasks,
    )
    T, objective_value, completion_time, solution_time, solver_name, status = GRA_Problem.GMRA_solve()

    T_df = pd.DataFrame(T, index=Q1_df.index, columns=Q1_df.columns)
    # 保留 CS1...CS10/Task1...Task10 标签并写 UTF-8 BOM。
    output.parent.mkdir(parents=True, exist_ok=True)
    T_df.to_csv(output, encoding="utf-8-sig")

    print_matrix("Q1", Q1_df)
    print_matrix("Q2", Q2_df)
    print_matrix("T", T_df)
    print("Solver =", solver_name)
    print("Status =", status)
    print("Average GMRA =", objective_value)
    print("Completion Time =", completion_time)
    print("Solution Time =", solution_time, "ms")
    print("Result CSV =", output)


if __name__ == "__main__":
    main()
