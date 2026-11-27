# ================ 详细中文说明（2026-11-20，仅注释） ================
# 文件：ECARGO/GMRATC/GMRATC_S1234.py
# 职责：通用 SCOS-S1234 整数规划；对应论文 Algorithm 1，支持图 7 和图 8 两个问题。
# 输入：Q1 质量、Q2 时间、L、La、t、q、P、循环次数、四种互斥任务集合。
# 输出：(T,质量目标,任务完成时间,求解毫秒)；路径时间数组取最大值。
# 求解器：默认 Gurobi，亦接受调用者显式传入的 PuLP solver。
# 随机与场景：类只优化给定输入；直接入口委托 s1234_runner，默认分别求解两种场景。
# 说明：本轮只更正/增加#注释；完整目录、接口和运行命令见项目文件完整说明.md。
# 文件用途：通用四结构整数规划，是综合实验和时间阈值实验使用的 GMRATC 实现。
# Q1=质量，Q2=单位资源耗时，P=选择概率，cycle_time=循环次数；J1/J2/J3/J4 对应 S1/S2/S3/S4。
# 返回 (分配矩阵, 质量指标, 完成时间, 求解毫秒数)；直接运行分别求解论文图 7 和图 8。
import numpy as np
import pandas as pd
import pulp

from ECARGO.runtime import extract_assignment, validate_inputs


# 类 GMRA：保存此文件的模型数据及方法。
class GMRA:
    # 用途：保存质量、时间、需求、容量、门槛及本结构所需参数，矩阵行为服务、列为任务。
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
    def __init__(self, Q1, Q2, L, La, t, q, P, cycle_time, parallel_subtasks, sequential_subtasks, selective_subtasks, loop_subtasks):
        self.Q1 = Q1
        self.Q2 = Q2
        self.L = L
        self.La = La
        self.t = t
        self.q = q
        self.m, self.n = Q1.shape
        self.J1 = parallel_subtasks
        self.J2 = sequential_subtasks
        self.J3 = selective_subtasks
        self.J4 = loop_subtasks
        self.c = cycle_time
        self.P = P  # 选择结构的任务选择概率

    # 计算任务总完成时间
    # 用途：返回每条并行路径加公共串行/选择/循环耗时的数组；调用方取最大值作为完成时间。
    # --- GMRA.calculate_total_time ---
    # 按并行最长、串行累加、选择概率及循环次数计算资源加权任务完成时间。
    # 参数 T：m×n 资源分配矩阵，元素表示原子工作量数量。
    # 返回/副作用：各并行路径时间数组；调用方取max。
    def calculate_total_time(self, T):
        total_time = np.zeros(len(self.J1))

        # 计算并行子任务中的一个任务路径的时间
        if self.J1:
            for j,j1 in enumerate(self.J1):
                parallel_time = np.sum(self.Q2[:, j1] * T[:, j1], axis=0)
                total_time[j] += parallel_time

        # 串行结构：累加串行子任务的完成时间
        if self.J2:
            sequential_time = np.sum(np.sum(self.Q2[:, self.J2] * T[:, self.J2], axis=0))
            total_time += sequential_time

        # 选择结构：子任务的平均时间
        if self.J3:
            selective_time = np.sum(np.sum(self.Q2[:, self.J3] * T[:, self.J3], axis=0) * self.P)
            total_time += selective_time

        # 循环结构：累加乘以循环时间
        if self.J4:
            loop_time = np.sum(self.Q2[:, self.J4] * T[:, self.J4]) * self.c  # 乘以循环时间
            total_time += loop_time
        return total_time

    # 用途：以非负整数表示资源分配，最大化质量并加入时间、任务需求、服务容量和质量门槛约束。
    # --- GMRA.GMRA_solve ---
    # 建立非负整数资源分配模型、调用所选求解器、验证并提取二维决策矩阵。
    # 参数 solver：显式 PuLP 求解器对象；None 的默认策略见文件头。
    # 返回/副作用：具体元组及秒/毫秒单位见文件头；只有校验通过的结果才输出。
    def GMRA_solve(self, solver=None):
        validate_inputs(self.Q1, self.L, self.La, self.q, Q2=self.Q2, t=self.t, P=self.P,
                        structures=[self.J1, self.J2, self.J3, self.J4])
        if not self.J1 or not self.J1 + self.J2 + self.J4:
            raise ValueError("原 S1234 公式要求并行集合与非选择集合非空；纯结构请使用 S1/S2/S3/S4。")
        if self.c < 1 or int(self.c) != self.c:
            raise ValueError("循环次数必须为正整数。")
        magent = range(self.m)
        nrole = range(self.n)
        # 定义问题
        PB = pulp.LpProblem("GRA_Problem", sense=pulp.LpMaximize)
        # 定义变量
        # x_ij[i,j]为非负整数资源数量；它不是0/1单选变量。
        x_ij = pulp.LpVariable.dict("x_ij", (magent, nrole), cat='Integer', lowBound=0)
        # 目标函数
        # 非选择任务质量除以其任务数，另加选择分支期望质量；循环次数不进入质量目标。
        J = self.J1 + self.J2 + self.J4
        PB += pulp.lpSum(pulp.lpSum(self.Q1[i, j] * x_ij[i, j] for i in magent) for j in J) / len(J) + pulp.lpSum(pulp.lpSum(self.Q1[i,j3] * x_ij[i,j3] for i in magent)*self.P[j] for j,j3 in enumerate(self.J3))
        # 约束条件
        # 对每条并行分支添加公共部分后分别约束 <=t；原实现依赖 J1 非空。
        for j1 in self.J1:
            PB += (pulp.lpSum(self.Q2[i, j1] * x_ij[i, j1] for i in magent) + pulp.lpSum(
                pulp.lpSum(self.Q2[i, j2] * x_ij[i, j2] for i in magent) for j2 in self.J2)
                   + pulp.lpSum(pulp.lpSum(self.Q2[i,j3] * x_ij[i,j3] for i in magent) * self.P[j] for j,j3 in enumerate(self.J3))
                   + pulp.lpSum(pulp.lpSum(self.Q2[i,j4] * x_ij[i,j4] for i in magent) for j4 in self.J4) * self.c<= self.t)
        for j in nrole:
            # 需求等式：每个任务收到的资源总量必须恰好等于L[j]。
            PB += pulp.lpSum(x_ij[i, j] for i in magent) == self.L[j]
        for i in magent:
            # 容量不等式：每个服务跨全部任务的分配总量不能超过La[i]。
            PB += pulp.lpSum(x_ij[i, j] for j in nrole) <= self.La[i]
            for j in nrole:
                # 资质约束：低于q的组合只能取0；等于q时允许分配。
                PB += self.Q1[i, j] * x_ij[i, j] >= self.q * x_ij[i, j]

        if solver is None:
            solver = pulp.GUROBI()
        #PB.writeLP('S1234')
        # 此处真正调用外部求解器；Optimal按当前求解器容差判断，未收紧MIPGap。
        PB.solve(solver)
        # 提取结果
        # 仅接受最优/有效决策值，并按数值行列索引提取，避免两位索引错位。
        T = extract_assignment(PB, x_ij, self.m, self.n)
        completion_time = max(self.calculate_total_time(T))
        solutiontime = int(round(PB.solutionTime * 1000))
        # 四项输出依次是分配矩阵、质量、结构完成时间、求解毫秒数；完成时间沿用 Q2 的输入单位。
        return T, pulp.value(PB.objective), completion_time, solutiontime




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
            print(txt.format(np.abs(x[i, j])), " ", end='')
        print()



# 入口：同一数学模型分别求解图 7 固定案例和图 8 随机混合问题。
# 直接运行入口：仅在作为脚本执行时触发；被其他模块导入不会自动跑实验。
# 入口行为：Q1 质量、Q2 时间、L、La、t、q、P、循环次数、四种互斥任务集合。；(T,质量目标,任务完成时间,求解毫秒)；路径时间数组取最大值。
def main():
    from ECARGO.runners.s1234 import main
    raise SystemExit(main())


if __name__ == "__main__":
    main()
