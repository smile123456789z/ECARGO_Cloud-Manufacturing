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
    L = [10] * 30
    La = [10, 20, 15, 10, 15, 10, 20, 20, 15, 30,
          15, 10, 15, 10, 25, 20, 30, 10, 20, 10,
          15, 20, 15, 25, 10, 10, 10, 25, 10, 20]
    Q1 = np.load('Q1.npy')  # 资质矩阵
    Q2 = np.load('Q2.npy')  # 时间矩阵
    J1 = [15, 16]
    J2 = list(range(30))
    for s in J1:
        J2.remove(s)
    m = Q1.shape[0]
    n = Q1.shape[1]
    q = 0.5
    t = 2000
    GRA_Problem = GMRA(Q1, Q2, L, La, t, q, J1, J2)
    T, objective_value, SolutionTime = GRA_Problem.GMRA_solve()
    df = pd.DataFrame(T)
    df.to_csv('S12_T.csv')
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
