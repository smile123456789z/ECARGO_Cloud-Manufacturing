
import numpy as np
import pulp


class GRACAR:
    def __init__(self, Q, L, C):
        self.m = Q.shape[0]  # agent数
        self.n = Q.shape[1]  # role数
        self.Q = Q
        self.L = L
        self.C = C

    def GRACAR_solve(self):
        magent = range(self.m)
        nrole = range(self.n)
        # 定义问题
        PB = pulp.LpProblem("GRA_Problem", sense=pulp.LpMaximize)
        # 定义变量
        x_ij = pulp.LpVariable.dict("x_ij", (magent, nrole), cat=pulp.LpBinary)
        # 目标函数
        PB += pulp.lpSum(pulp.lpSum(Q[i, j] * x_ij[i, j] for i in magent) for j in nrole)
        # 约束条件
        for i in magent:
            PB += (pulp.lpSum(x_ij[i, j] for j in nrole) <= 1)
        for j in nrole:
            PB += (pulp.lpSum(x_ij[i, j] for i in magent) == self.L[j])
            for i1 in magent:
                for i2 in range(i1+1, self.m):
                    PB += (self.C[i1, i2]*(x_ij[i1, j] + x_ij[i2, j]) <= 1)

        PB.solve()
        T = [v.varValue for v in PB.variables()]
        y = PB.variables()
        return T, pulp.value(PB.objective), PB.solutionTime



L = [2, 3, 5, 2]
Q = np.array([
    [0.35, 0.82, 0.58, 0.45],
    [0.84, 0.88, 0.86, 0.36],
    [0.96, 0.51, 0.45, 0.64],
    [0.22, 0.33, 0.68, 0.33],
    [0.35, 0.80, 0.58, 0.35],
    [0.84, 0.85, 0.86, 0.36],
    [0.96, 0.90, 0.88, 0.87],
    [0.55, 0.23, 0.45, 0.58],
    [0.65, 0.34, 0.78, 0.18],
    [0.62, 0.78, 0.68, 0.31],
    [0.96, 0.50, 0.10, 0.73],
    [0.20, 0.50, 0.80, 0.96],
    [0.38, 0.54, 0.72, 0.20],
    [0.91, 0.31, 0.34, 0.15],
    [0.45, 0.68, 0.53, 0.49],
    [0.78, 0.67, 0.80, 0.62]])
C = np.array([
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
m = Q.shape[0]
n = Q.shape[1]
GRACAR_Problem = GRACAR(Q, L, C)
ori_T, objective_value, SolutionTime = GRACAR_Problem.GRACAR_solve()
T = np.array([[ori_T[i * n + j] for j in range(n)] for i in range(m)])
print("T=", T)
print("Total GRACAR =", objective_value)
print("Time = ", SolutionTime)