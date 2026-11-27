# ================ 详细中文说明（2026-11-20，仅注释） ================
# 文件：ECARGO/GMRA_q.py
# 职责：无时间约束的基础 GMRA 质量最大化整数规划；随机实验用它确定基准分配。
# 输入：Q(m×n)、L(n)、La(m)、q；直接运行使用内置 6×3 数据。
# 输出：GMRA_solve 返回 (T,总质量,求解秒数)；直接运行只打印，不保存实验目录。
# 求解器：PuLP API 的 solver=None 保留默认求解器；比较实验显式传入 Gurobi。
# 随机与场景：模型本身无随机输入；最佳矩阵可能随等价最优解选择变化，耗时会变化。
# 说明：本轮只更正/增加#注释；完整目录、接口和运行命令见项目文件完整说明.md。
# 文件用途：仅按服务质量优化资源指派的基础 GMRA 模型，也是随机实验生成时间基准的工具。
# Q[i,j] 是质量，L[j] 是任务需求，La[i] 是服务容量；决策变量是非负整数资源量。
# 本文件不含完成时间约束；GMRA_solve 返回 (分配矩阵, 总质量, 求解秒数)。
# 开发者：欧阳利鑫
# 开发时间：2023/11/16 16:18
import numpy as np
import pulp

from ECARGO.runtime import extract_assignment, validate_inputs


# 类 GMRA：保存此文件的模型数据及方法。
class GMRA:
    # 用途：保存质量矩阵、任务需求、服务容量和质量门槛，并确定 m 与 n。
    # --- GMRA.__init__ ---
    # 保存构造参数并建立本对象需要的状态；构造本身不等于完成一次求解。
    # 参数 Q：m×n 质量矩阵，行=服务、列=任务。
    # 参数 L：n 项整数任务需求，约束 T 的列和。
    # 参数 La：m 项整数服务容量，限制 T 的行和。
    # 参数 q：最低质量门槛；现有模型允许 Q=q。
    # 返回/副作用：不返回计算解；状态保存在对象属性。
    def __init__(self, Q, L, La, q):
        self.m = Q.shape[0]  # agent数
        self.n = Q.shape[1]  # role数
        self.Q = Q
        self.L = L
        self.La = La
        self.q = q

    # 用途：构建并求解整数规划；列和等于 L、行和不超过 La，低于 q 的服务不能分配资源。
    # --- GMRA.GMRA_solve ---
    # 建立非负整数资源分配模型、调用所选求解器、验证并提取二维决策矩阵。
    # 参数 solver：显式 PuLP 求解器对象；None 的默认策略见文件头。
    # 返回/副作用：具体元组及秒/毫秒单位见文件头；只有校验通过的结果才输出。
    def GMRA_solve(self, solver=None):
        validate_inputs(self.Q, self.L, self.La, self.q)
        magent = range(self.m)
        nrole = range(self.n)
        # 定义问题
        PB = pulp.LpProblem("GRA_Problem", sense=pulp.LpMaximize)
        # 定义变量
        # x_ij[i,j]为非负整数资源数量；它不是0/1单选变量。
        x_ij = pulp.LpVariable.dict("x_ij", (magent, nrole), cat='Integer', lowBound=0)
        # 目标函数
        # 目标：累加所有服务/任务的质量×资源量；这里不除以任务数，也不按时间加权。
        PB += pulp.lpSum(pulp.lpSum(self.Q[i, j] * x_ij[i, j] for i in magent) for j in nrole)
        # 约束条件
        for j in nrole:
            # 需求等式：每个任务收到的资源总量必须恰好等于L[j]。
            PB += pulp.lpSum(x_ij[i, j] for i in magent) == self.L[j]
        for i in magent:
            # 容量不等式：每个服务跨全部任务的分配总量不能超过La[i]。
            PB += pulp.lpSum(x_ij[i, j] for j in nrole) <= self.La[i]
            for j in nrole:
                # 当 Q[i,j] < q 时，该不等式配合 x>=0 强制 x=0；等于 q 时允许分配。
                # 资质约束：低于q的组合只能取0；等于q时允许分配。
                PB += self.Q[i, j] * x_ij[i, j] >= self.q * x_ij[i, j]

        # 保留默认求解器；论文实验可以显式传入 Gurobi，模型公式不变。
        # 此处真正调用外部求解器；Optimal按当前求解器容差判断，未收紧MIPGap。
        PB.solve(solver)
        # 提取结果
        # 仅接受最优/有效决策值，并按数值行列索引提取，避免两位索引错位。
        T = extract_assignment(PB, x_ij, self.m, self.n)
        # 返回的 PB.solutionTime 原样以秒计，与综合 GMRATC/NSGA2/Greedy 的毫秒返回值不同。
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


# 入口示例：使用内置 6×3 质量数据验证基础指派，不读取外部数据文件。
# 直接运行入口：仅在作为脚本执行时触发；被其他模块导入不会自动跑实验。
# 入口行为：Q(m×n)、L(n)、La(m)、q；直接运行使用内置 6×3 数据。；GMRA_solve 返回 (T,总质量,求解秒数)；直接运行只打印，不保存实验目录。
def main():
    L = [20, 20, 50]
    La = [20, 30, 10, 10, 20, 20]
    Q = np.array([
        [0.65, 0.40, 0.58],
        [0.44, 0.38, 0.46],
        [0.75, 0.80, 0.68],
        [0.56, 0.35, 0.45],
        [0.62, 0.50, 0.46],
        [0.94, 0.55, 0.60],
    ])  # 质量/资质矩阵：本模型最大化 Q，并非最小化成本。

    q = 0.5  # 能力阈值
    m = Q.shape[0]
    n = Q.shape[1]
    GRA_Problem = GMRA(Q, L, La, q)
    T, objective_value, SolutionTime = GRA_Problem.GMRA_solve()
    print("Q = ")
    printDMatrix(Q, m, n)
    print("T = ")
    printDMatrix(T, m, n)
    print("Total GMRA =", objective_value)
    print("Time = ", SolutionTime)


if __name__ == "__main__":
    main()
