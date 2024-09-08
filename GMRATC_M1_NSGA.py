# 开发者：欧阳利鑫
# 开发时间：2023/12/21 19:56
import numpy as np
import geatpy as ea


class GMRA(ea.Problem):
    def __init__(self, Q, P, L, La, t):
        name = 'MyProblem'
        self.m = Q.shape[0]
        self.n = Q.shape[1]
        self.L = L
        self.La = La
        self.Q = Q
        self.P = P
        self.t = t
        M = 1
        maxormin = [-1]  # 1：目标最小化；-1：目标最大化
        Dim = self.m * self.n
        varTypes = [1] * Dim  # 初始化varTypes（决策变量的类型，元素为0表示对应的变量是连续的；1表示是离散的）
        lb = [0] * Dim  # 决策变量下界
        ub = [100] * Dim  # 决策变量上界
        lbin = [1] * Dim  # 决策变量下边界（0表示不包含该变量的下边界，1表示包含）
        ubin = [1] * Dim  # 决策变量上边界（0表示不包含该变量的上边界，1表示包含）
        ea.Problem.__init__(self, name, M, maxormin, Dim, varTypes, lb, ub, lbin, ubin)

    def aimFunc(self, pop):
        x = pop.Phen
        Agents = range(self.m)
        Roles = range(self.n)
        n = self.n
        Assignments = [i * n + j for i in Agents for j in Roles]
        pop.ObjV = np.sum([x[:, [index]] * self.Q[int(index / n)][index % n] for index in Assignments], 0)
        CV = []
        for j in Roles:
            CV.append(np.abs(np.sum([x[:, [i * n + j]] for i in Agents], 0) - self.L[j]))
        for i in Agents:
            CV.append(np.sum([x[:, [i * n + j]] for j in Roles], 0) - self.La[i])
            CV.append(np.sum([x[:, [i * n + j]] * self.P[i, j] for j in Roles], 0) - self.t)
        pop.CV = np.hstack(CV)


def GMRA_solve(problem):
    Encoding = 'RI'
    NIND = 200
    Field = ea.crtfld(Encoding, problem.varTypes, problem.ranges, problem.borders)
    population = ea.Population(Encoding, Field, NIND)
    myAlgorithm = ea.soea_DE_rand_1_L_templet(problem, population)
    myAlgorithm.MAXGEN = 800
    myAlgorithm.logTras = 0
    myAlgorithm.drawing = 0
    myAlgorithm.recOper.XOVR = 0.8  # 交叉概率
    myAlgorithm.mutOper.F = 0.6  # 变异概率
    [BestIndi, population] = myAlgorithm.run()
    SolutionTime = myAlgorithm.passTime
    BestIndi.save()
    return BestIndi, population, SolutionTime


def printDMatrix(x, m, n):
    txt = "{:.2f}"
    for i in range(m):
        for j in range(n):
            print(txt.format(x[i, j]), " ", end='')
        print()


def printIMatrix(x, m, n):
    txt = "{:2}"
    for i in range(m):
        for j in range(n):
            print(txt.format(x[i * n + j]), " ", end='')
        print()


if __name__ == '__main__':
    L = [20, 20, 50]
    La = [20, 30, 10, 10, 20, 20]
    Q1 = np.array([
        [0.65, 0.40, 0.58],
        [0.44, 0.38, 0.46],
        [0.75, 0.80, 0.68],
        [0.56, 0.35, 0.45],
        [0.62, 0.50, 0.46],
        [0.94, 0.55, 0.60],
    ])  # 成本矩阵
    Q2 = np.array([
        [0.50, 0.63, 0.45],
        [0.84, 0.70, 0.89],
        [0.43, 0.46, 0.58],
        [0.70, 0.92, 0.55],
        [0.60, 0.42, 0.60],
        [0.45, 0.75, 0.65],
    ])  # 时间矩阵
    t = 15  # 时间阈值
    nagent = Q1.shape[0]
    nrole = Q1.shape[1]
    print('Q=')
    printDMatrix(Q1, nagent, nrole)
    problem = GMRA(Q1, Q2, L, La, t)
    BestIndi, population, SolutionTime = GMRA_solve(problem)
    print('SolutionTime =', SolutionTime)
    print('最优的目标函数值为：%s' % BestIndi.ObjV[0][0])
    print('最优的控制变量值为：')
    printIMatrix(BestIndi.Phen[0, :], nagent, nrole)
