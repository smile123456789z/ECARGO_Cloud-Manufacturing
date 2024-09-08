import numpy as np
import pulp


class GMRA:
    def __init__(self, Q, L, La):
        self.m = Q.shape[0]  # agent数
        self.n = Q.shape[1]  # role数
        self.Q = Q
        self.L = L
        self.La = La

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
        for i in magent:
            PB += (pulp.lpSum(x_ij[i, j] for j in nrole) <= self.La[i])
        for j in nrole:
            PB += (pulp.lpSum(x_ij[i, j] for i in magent) == self.L[j])

        PB.solve()
        T = [v.varValue for v in PB.variables()]
        return T, pulp.value(PB.objective), int(round(PB.solutionTime*1000))


def printDMatrix(x, m, n):
    txt = "{:.2f}"
    for i in range(m):
        for j in range(n):
            print(txt.format(x[i, j]), " ", end='')
        print()


if __name__ == '__main__':
    L = [1500, 500, 1000, 2000, 500]
    La = [1050, 1000, 1250, 1000, 500, 1000, 500, 750, 800]
    Q = np.array([
        [0.55, 0.97, 0.69, 0.43, 0.65],
        [0.40, 0.71, 0.60, 0.74, 0.91],
        [0.71, 0.80, 0.66, 0.57, 0.69],
        [0.59, 0.40, 0.87, 0.97, 0.74],
        [0.91, 0.70, 0.73, 0.48, 0.60],
        [0.50, 0.71, 0.83, 0.74, 0.71],
        [0.71, 0.80, 0.56, 0.57, 0.69],
        [0.40, 0.71, 0.60, 0.64, 0.91],
        [0.68, 0.70, 0.66, 0.57, 0.76],
    ])  # 资质矩阵

    m = Q.shape[0]
    n = Q.shape[1]
    GRA_Problem = GMRA(Q, L, La)
    ori_T, objective_value, SolutionTime = GRA_Problem.GMRA_solve()
    T = np.array([[ori_T[i * n + j] for j in range(n)] for i in range(m)])
    print("Q = ")
    printDMatrix(Q, m, n)
    print("T = ")
    printDMatrix(T, m, n)
    print("Total GMRA =", objective_value)
    print("Time = ", SolutionTime, 'ms')
