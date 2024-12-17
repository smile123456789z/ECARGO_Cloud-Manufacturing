# 开发者：欧阳利鑫
# 开发时间：2023/11/16 16:18
import numpy as np
import pulp


class GMRA:
    def __init__(self, Q, L, La, q):
        self.m = Q.shape[0]  # agent数
        self.n = Q.shape[1]  # role数
        self.Q = Q
        self.L = L
        self.La = La
        self.q = q

    def GMRA_solve(self):
        magent = range(self.m)
        nrole = range(self.n)
        # 定义问题
        PB = pulp.LpProblem("GRA_Problem", sense=pulp.LpMaximize)
        # 定义变量
        x_ij = pulp.LpVariable.dict("x_ij", (magent, nrole), cat='Integer', lowBound=0)
        # 目标函数
        PB += pulp.lpSum(pulp.lpSum(self.Q[i, j] * x_ij[i, j] for i in magent) for j in nrole)
        # 约束条件
        for j in nrole:
            PB += pulp.lpSum(x_ij[i, j] for i in magent) == self.L[j]
        for i in magent:
            PB += pulp.lpSum(x_ij[i, j] for j in nrole) <= self.La[i]
            for j in nrole:
                PB += self.Q[i, j] * x_ij[i, j] >= self.q * x_ij[i, j]

        PB.solve()
        # 提取结果
        T = np.zeros((self.m, self.n))  # 初始化结果数组
        for i in magent:
            for j in nrole:
                T[i][j] = x_ij[i, j].varValue  # 按照原始顺序提取变量值
        return T, pulp.value(PB.objective), PB.solutionTime


def printDMatrix(x, m, n):
    txt = "{:.2f}"
    for i in range(m):
        for j in range(n):
            print(txt.format(x[i, j]), " ", end='')
        print()


if __name__ == '__main__':
    L = [20, 20, 50]
    La = [20, 30, 10, 10, 20, 20]
    Q = np.array([
        [0.65, 0.40, 0.58],
        [0.44, 0.38, 0.46],
        [0.75, 0.80, 0.68],
        [0.56, 0.35, 0.45],
        [0.62, 0.50, 0.46],
        [0.94, 0.55, 0.60],
    ])  # 成本矩阵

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
