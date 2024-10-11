import numpy as np
import pandas as pd
import pulp
import GMRA_q
import random as rd


class GMRA:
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

    def GMRA_solve(self):
        magent = range(self.m)
        nrole = range(self.n)
        # 定义问题
        PB = pulp.LpProblem("GRA_Problem", sense=pulp.LpMaximize)
        # 定义变量
        x_ij = pulp.LpVariable.dict("x_ij", (magent, nrole), cat='Integer', lowBound=0)
        # 目标函数
        PB += pulp.lpSum(pulp.lpSum(self.Q[i, j] * x_ij[i, j] for i in magent) for j in nrole) / self.n
        # 约束条件
        for j1 in self.J1:
            PB += pulp.lpSum(self.P[i1, j1] * x_ij[i1, j1] for i1 in magent) + pulp.lpSum(
                pulp.lpSum(self.P[i2, j2] * x_ij[i2, j2] for i2 in magent) for j2 in self.J2) <= self.t
        for j in nrole:
            PB += pulp.lpSum(x_ij[i, j] for i in magent) == self.L[j]
        for i in magent:
            PB += pulp.lpSum(x_ij[i, j] for j in nrole) <= self.La[i]
            for j in nrole:
                PB += self.Q[i, j] * x_ij[i, j] >= self.q * x_ij[i, j]

        solver = pulp.GUROBI()
        PB.writeLP('S12')
        PB.solve(solver)
        T = [v.varValue for v in PB.variables()]
        return T, pulp.value(PB.objective), PB.solutionTime


def printDMatrix(x, m, n):
    txt = "{:.2f}"
    for i in range(m):
        for j in range(n):
            print(txt.format(x[i, j]), " ", end='')
        print()


if __name__ == '__main__':
    """L = [10] * 30
    La = [10, 20, 15, 10, 15, 10, 20, 20, 15, 30,
          15, 10, 15, 10, 25, 20, 30, 10, 20, 10,
          15, 20, 15, 25, 10, 10, 10, 25, 10, 20]
    Q1 = np.load('Q1.npy')  # 资质矩阵
    Q2 = np.load('Q2.npy')  # 时间矩阵
    J1 = [15, 16]
    J2 = list(range(30))
    for s in J1:
        J2.remove(s)"""
    m=20
    n=20
    q = 0.5  # 资质阈值
    Q1 = (np.random.randn(m, n) + 7) / 10
    for i_index in range(m):
        for j_index in range(n):
            if Q1[i_index, j_index] <= 0 or Q1[i_index, j_index] >= 1:
                Q1[i_index, j_index] = rd.uniform(0, 1)
    Q2 = Q1 * 10 + np.random.randn(m, n)
    La = np.random.randint(low=2, high=10, size=m, dtype='int')
    L = np.random.randint(low=1, high=np.sum(La) / n, size=n, dtype='int')
    ori_GMRA_T, _, _ = GMRA_q.GMRA(Q1, L, La, q).GMRA_solve()
    GMRA_T = np.array([[ori_GMRA_T[i1 * n + j] for j in range(n)] for i1 in range(m)])
    p = np.random.randint(low=1, high=10, size=n, dtype='int')
    p = p / np.sum(p)  # 选择模式子任务概率
    J1 = [1, 2]
    J2 = list(range(n))
    for s in J1:
        J2.remove(s)
    t = np.max(np.sum(Q2[:,J1]*GMRA_T[:,J1], axis=0))+np.sum(Q2[:,J2]*GMRA_T[:,J2])
    m = Q1.shape[0]
    n = Q1.shape[1]
    GRA_Problem = GMRA(Q1, Q2, L, La, t, q, J1, J2)
    ori_T, objective_value, SolutionTime = GRA_Problem.GMRA_solve()
    T = np.array([[ori_T[i * n + j] for j in range(n)] for i in range(m)])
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
