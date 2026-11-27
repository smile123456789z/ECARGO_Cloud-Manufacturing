# ================ 详细中文说明（2026-11-20，仅注释） ================
# 文件：ECARGO/GMRATC/GMRATC_S12.py
# 职责：并行加串行整数规划；用于图 7 的固定 30×30 案例。
# 输入：Q、P 时间、L、La、t、q、J1 并行集合、J2 串行集合。
# 输出：(T,平均累计质量,秒)；入口将图 7 数据和结果保存到 outputs/basic。
# 求解器：默认及论文入口均使用 Gurobi；并行集合为空时拒绝输入。
# 随机与场景：figure7(profile) 定位项目 NPY 并做记录中的内存容量覆盖。
# 说明：本轮只更正/增加#注释；完整目录、接口和运行命令见项目文件完整说明.md。
# 文件用途：混合并行 J1 与串行 J2 的整数规划，每条并行分支都加上公共串行部分的耗时。
# 参数 Q 是质量矩阵，P 是时间矩阵；使用 PuLP/Gurobi，返回矩阵、质量和求解秒数。
# 论文入口将输入、参数、分配和结果保存到独立输出目录，不再覆盖工作目录文件。
import numpy as np
import pandas as pd
import pulp

from ECARGO.runtime import extract_assignment, validate_inputs, profile_parser, save_basic_result
from ECARGO.scenarios import figure7


# 类 GMRA：保存此文件的模型数据及方法。
class GMRA:
    # 用途：保存质量、时间、需求、容量、门槛及本结构所需参数，矩阵行为服务、列为任务。
    # --- GMRA.__init__ ---
    # 保存构造参数并建立本对象需要的状态；构造本身不等于完成一次求解。
    # 参数 Q：m×n 质量矩阵，行=服务、列=任务。
    # 参数 P：m×n 单位耗时矩阵；此单结构文件的大写P不是选择概率。
    # 参数 L：n 项整数任务需求，约束 T 的列和。
    # 参数 La：m 项整数服务容量，限制 T 的行和。
    # 参数 t：任务完成时间上限，单位与时间矩阵相同。
    # 参数 q：最低质量门槛；现有模型允许 Q=q。
    # 参数 J1：并行任务索引。
    # 参数 J2：串行任务索引。
    # 返回/副作用：不返回计算解；状态保存在对象属性。
    def __init__(self, Q, P, L, La, t, q, J1, J2):
        self.m = Q.shape[0]  # agent数
        self.n = Q.shape[1]  # role数
        self.Q = Q
        self.P = P
        self.L = L
        self.La = La
        self.t = t
        self.q = q
        self.J1 = J1
        self.J2 = J2

    # 用途：以非负整数表示资源分配，最大化质量并加入时间、任务需求、服务容量和质量门槛约束。
    # --- GMRA.GMRA_solve ---
    # 建立非负整数资源分配模型、调用所选求解器、验证并提取二维决策矩阵。
    # 参数 solver：显式 PuLP 求解器对象；None 的默认策略见文件头。
    # 返回/副作用：具体元组及秒/毫秒单位见文件头；只有校验通过的结果才输出。
    def GMRA_solve(self, solver=None):
        validate_inputs(self.Q, self.L, self.La, self.q, Q2=self.P, t=self.t,
                        structures=[self.J1, self.J2, [], []], P=[])
        if not self.J1:
            raise ValueError("原 S12 模型要求并行集合非空；纯串行任务请使用 S2，避免改变本模型公式。")
        magent = range(self.m)
        nrole = range(self.n)
        # 定义问题
        PB = pulp.LpProblem("GRA_Problem", sense=pulp.LpMaximize)
        # 定义变量
        # x_ij[i,j]为非负整数资源数量；它不是0/1单选变量。
        x_ij = pulp.LpVariable.dict("x_ij", (magent, nrole), cat='Integer', lowBound=0)
        # 目标函数
        PB += pulp.lpSum(pulp.lpSum(self.Q[i, j] * x_ij[i, j] for i in magent) for j in nrole) / self.n
        # 约束条件
        # 每条并行分支加J2公共串行时间后分别要求<=t；上方已拒绝空J1，避免漏约束。
        for j1 in self.J1:
            PB += pulp.lpSum(self.P[i1, j1] * x_ij[i1, j1] for i1 in magent) + pulp.lpSum(
                pulp.lpSum(self.P[i2, j2] * x_ij[i2, j2] for i2 in magent) for j2 in self.J2) <= self.t
        for j in nrole:
            # 需求等式：每个任务收到的资源总量必须恰好等于L[j]。
            PB += pulp.lpSum(x_ij[i, j] for i in magent) == self.L[j]
        for i in magent:
            # 容量不等式：每个服务跨全部任务的分配总量不能超过La[i]。
            PB += pulp.lpSum(x_ij[i, j] for j in nrole) <= self.La[i]
            for j in nrole:
                # 资质约束：低于q的组合只能取0；等于q时允许分配。
                PB += self.Q[i, j] * x_ij[i, j] >= self.q * x_ij[i, j]

        if solver is None:
            solver = pulp.GUROBI()
        # 不在求解方法内覆盖工作目录的 LP 文件，数学模型保持不变。
        # 此处真正调用外部求解器；Optimal按当前求解器容差判断，未收紧MIPGap。
        PB.solve(solver)
        # 仅接受最优/有效决策值，并按数值行列索引提取，避免两位索引错位。
        T = extract_assignment(PB, x_ij, self.m, self.n)
        return T, pulp.value(PB.objective), PB.solutionTime


# 用途：按两位小数逐行打印矩阵，便于查看输入与资源分配结果。
# --- printDMatrix ---
# 逐行打印 m×n 矩阵，保留两位小数；只影响控制台展示。
# 参数 x：用于打印的数值矩阵。
# 参数 m：服务行数；图8限制在8—30。
# 参数 n：任务列数。
# 返回/副作用：None；仅控制台输出。
def printDMatrix(x, m, n):
    txt = "{:.2f}"
    for i in range(m):
        for j in range(n):
            print(txt.format(x[i, j]), " ", end='')
        print()


# 入口从项目 GMRATC 目录读取固定 NPY，索引15、16（论文ST16/ST17）并行，其余串行。
# 直接运行入口：仅在作为脚本执行时触发；被其他模块导入不会自动跑实验。
# 入口行为：Q、P 时间、L、La、t、q、J1 并行集合、J2 串行集合。；(T,平均累计质量,秒)；入口将图 7 数据和结果保存到 outputs/basic。
def main():
    args = profile_parser("论文图 7：并行与串行的 30×30 案例").parse_args()
    instance = figure7(args.profile)
    Q1, Q2, L, La = (instance[key] for key in ("Q1", "Q2", "L", "La"))
    J1, J2 = instance["parallel_subtasks"], instance["sequential_subtasks"]
    m = Q1.shape[0]
    n = Q1.shape[1]
    q = 0.5
    t = 2000
    GRA_Problem = GMRA(Q1, Q2, L, La, t, q, J1, J2)
    T, objective_value, SolutionTime = GRA_Problem.GMRA_solve(pulp.GUROBI(msg=not args.quiet))
    print("Q1 = ")
    printDMatrix(Q1, m, n)
    print("Q2 = ")
    printDMatrix(Q2, m, n)
    print("T = ")
    printDMatrix(T, m, n)
    print("Total GMRA =", objective_value)
    print(t)
    print("Completion Time =", [np.sum(Q2[:, j] * T[:, j], axis=0) + np.sum(Q2[:, J2] * T[:, J2]) for j in J1])
    print("Solution Time = ", int(round(SolutionTime * 1000)), 'ms')
    save_basic_result("S12_Figure7", args, Q1, Q2, L, La, t, q, T, objective_value, SolutionTime,
                      J1=J1, J2=J2, input_changes=instance["input_changes"])


if __name__ == "__main__":
    main()
