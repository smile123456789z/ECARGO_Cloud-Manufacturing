# ================ 详细中文说明（2026-11-20，仅注释） ================
# 文件：ECARGO/GMRATC/GMRATC_S1.py
# 职责：纯并行 SCOS-S1；所有分支分别受 t 限制，质量总和除以任务数。
# 输入：Q 质量、P 时间矩阵、L、La、t、q；内置 5×5 数据。
# 输出：(T,平均累计质量,秒)；命令行另保存实际输入、T 与 result.json。
# 求解器：GMRA_solve 默认 Gurobi；论文命令行入口显式配置 Gurobi。
# 随机与场景：固定输入；paper 配置在内存对齐两项时间，不修改原始数值定义。
# 说明：本轮只更正/增加#注释；完整目录、接口和运行命令见项目文件完整说明.md。
# 文件用途：纯并行任务的整数规划；每个任务耗时各自不超过 t，等价于最长任务路径不超过 t。
# 参数 Q 是质量矩阵，P 是时间矩阵（不是选择概率）；目标是总质量除以任务数 n。
# 使用 PuLP 建模并指定 Gurobi；返回求解时间的单位是秒。
import numpy as np
import pulp

from ECARGO.runtime import extract_assignment, validate_inputs, profile_parser, save_basic_result
from ECARGO.scenarios import apply_bearing_profile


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
    # 返回/副作用：不返回计算解；状态保存在对象属性。
    def __init__(self, Q, P, L, La, t, q):
        self.m = Q.shape[0]  # agent数
        self.n = Q.shape[1]  # role数
        self.Q = Q
        self.P = P
        self.L = L
        self.La = La
        self.t = t
        self.q = q

    # 用途：以非负整数表示资源分配，最大化质量并加入时间、任务需求、服务容量和质量门槛约束。
    # --- GMRA.GMRA_solve ---
    # 建立非负整数资源分配模型、调用所选求解器、验证并提取二维决策矩阵。
    # 参数 solver：显式 PuLP 求解器对象；None 的默认策略见文件头。
    # 返回/副作用：具体元组及秒/毫秒单位见文件头；只有校验通过的结果才输出。
    def GMRA_solve(self, solver=None):
        validate_inputs(self.Q, self.L, self.La, self.q, Q2=self.P, t=self.t)
        magent = range(self.m)
        nrole = range(self.n)
        # 定义问题
        PB = pulp.LpProblem("GRA_Problem", sense=pulp.LpMaximize)
        # 定义变量
        # x_ij[i,j]为非负整数资源数量；它不是0/1单选变量。
        x_ij = pulp.LpVariable.dict("x_ij", (magent, nrole), cat='Integer', lowBound=0)
        # 目标函数
        PB += pulp.lpSum(pulp.lpSum(self.Q[i, j] * x_ij[i, j] for i in magent) for j in nrole)/self.n
        # 约束条件
        for i in magent:
            # 容量不等式：每个服务跨全部任务的分配总量不能超过La[i]。
            PB += (pulp.lpSum(x_ij[i, j] for j in nrole) <= self.La[i])

        for j in nrole:
            # 需求等式：每个任务收到的资源总量必须恰好等于L[j]。
            PB += (pulp.lpSum(x_ij[i, j] for i in magent) == self.L[j])
            # 每个任务单独限制耗时，表达并行结构的最大分支时间约束。
            PB += (pulp.lpSum(self.P[i, j] * x_ij[i, j] for i in magent) <= self.t)
        for i in magent:
            for j in nrole:
                # 资质约束：低于q的组合只能取0；等于q时允许分配。
                PB += (self.Q[i, j] * x_ij[i, j] >= self.q * x_ij[i, j])

        if solver is None:
            solver = pulp.GUROBI()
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


# 入口示例：保留内置输入；paper 模式按参数记录对齐论文表 1。
# 直接运行入口：仅在作为脚本执行时触发；被其他模块导入不会自动跑实验。
# 入口行为：Q 质量、P 时间矩阵、L、La、t、q；内置 5×5 数据。；(T,平均累计质量,秒)；命令行另保存实际输入、T 与 result.json。
def main():
    args = profile_parser("论文 SCOS-S1 并行案例").parse_args()
    L = [1500, 500, 1000, 2000, 500]
    La = [1750, 2000, 1250, 2000, 2500]
    Q1 = np.array([
        [0.55, 0.97, 0.69, 0.43, 0.65],
        [0.40, 0.71, 0.60, 0.74, 0.91],
        [0.71, 0.80, 0.66, 0.57, 0.69],
        [0.59, 0.40, 0.87, 0.97, 0.74],
        [0.91, 0.70, 0.73, 0.48, 0.60],
    ])  # 资质矩阵
    Q2 = np.array([
        [6.29, 10.88, 7.89, 5.52, 6.50],
        [4.82, 5.73, 6.86, 8.05, 9.75],
        [7.29, 8.35, 4.79, 5.83, 6.22],
        [7.64, 5.85, 8.21, 11.82, 9.34],
        [10.23, 7.61, 8.69, 5.54, 7.27],
    ])  # 时间矩阵
    Q2, input_changes = apply_bearing_profile(Q2, args.profile)
    t = 16000  # 时间阈值
    q = 0.5  # 资质阈值
    m = Q1.shape[0]
    n = Q1.shape[1]
    GRA_Problem = GMRA(Q1, Q2, L, La, t, q)
    T, objective_value, SolutionTime = GRA_Problem.GMRA_solve(pulp.GUROBI(msg=not args.quiet))

    print("Q1 = ")
    printDMatrix(Q1, m, n)
    print("Q2 = ")
    printDMatrix(Q2, m, n)
    print("T = ")
    printDMatrix(T, m, n)
    print("Average GMRA =", objective_value)
    print("Completion Time =", np.max(np.sum(Q2*T, axis=0)))
    print("Solution Time = ", int(round(SolutionTime*1000)), 'ms')
    save_basic_result("S1", args, Q1, Q2, L, La, t, q, T, objective_value, SolutionTime,
                      input_changes=input_changes)


if __name__ == "__main__":
    main()
