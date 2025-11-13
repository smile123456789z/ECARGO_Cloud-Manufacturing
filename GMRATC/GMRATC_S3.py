# 开发者：欧阳利鑫
# 开发时间：2024/3/4 14:28

import numpy as np
import pulp


class GMRA:
    def __init__(self, Q, P, L, La, t, p, q):
        self.m = Q.shape[0]  # agent数
        self.n = Q.shape[1]  # role数
        self.Q = Q
        self.P = P
        self.L = L
        self.La = La
        self.t = t
        self.p = p
        self.q = q

    def GMRA_solve(self):
        magent = range(self.m)
        nrole = range(self.n)
        # 定义问题
        PB = pulp.LpProblem("GRA_Problem", sense=pulp.LpMaximize)
        # 定义变量
        x_ij = pulp.LpVariable.dict("x_ij", (magent, nrole), cat='Integer', lowBound=0)
        # 目标函数
        PB += pulp.lpSum(pulp.lpSum(self.Q[i, j] * x_ij[i, j] for i in magent) * self.p[j] for j in nrole)
        # 约束条件
        for i in magent:
            PB += (pulp.lpSum(x_ij[i, j] for j in nrole) <= self.La[i])
        PB += (pulp.lpSum(pulp.lpSum(self.P[i, j] * x_ij[i, j] for i in magent) * self.p[j] for j in nrole) <= self.t)
        for j in nrole:
            PB += (pulp.lpSum(x_ij[i, j] for i in magent) == self.L[j])
        for i in magent:
            for j in nrole:
                PB += (self.Q[i, j] * x_ij[i, j] >= self.q * x_ij[i, j])
        PB.solve()
        T = [v.varValue for v in PB.variables()]
        return T, pulp.value(PB.objective), PB.solutionTime


def printDMatrix(x, m, n):
    txt = "{:.2f}"
    for i in range(m):
        for j in range(n):
            print(txt.format(x[i, j]), " ", end='')
        print()


if __name__ == '__main__':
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
    p = [0.25, 0.2, 0.1, 0.15, 0.3]
    t = 8200  # 时间阈值
    q = 0.5
    m = Q1.shape[0]
    n = Q1.shape[1]
    GRA_Problem = GMRA(Q1, Q2, L, La, t, p, q)
    ori_T, objective_value, SolutionTime = GRA_Problem.GMRA_solve()
    T = np.array([[ori_T[i * n + j] for j in range(n)] for i in range(m)])
    print("Q1 = ")
    printDMatrix(Q1, m, n)
    print("Q2 = ")
    printDMatrix(Q2, m, n)
    print("T = ")
    printDMatrix(T, m, n)
    print("Total GMRA =", objective_value)
    print("Completion_time =", np.sum(np.sum(T*Q2,axis=0)*p))
    print("Time = ", int(round(SolutionTime*1000)), 'ms')
