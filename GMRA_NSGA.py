# 开发者：欧阳利鑫
# 开发时间：2023/9/15 22:25
import numpy as np
import geatpy as ea


class GMRA(ea.Problem):
    def __init__(self, Q, L, La):
        name = 'MyProblem'
        self.m = Q.shape[0]
        self.n = Q.shape[1]
        self.L = L
        self.La = La
        self.Q = Q
        M = 1
        maxormins = [-1]  # 1：最小化该目标；-1：最大化该目标
        Dim = self.m * self.n
        varTypes = [1] * Dim  # 初始化varTypes（决策变量的类型，元素为0表示对应的变量是连续的；1表示是离散的）
        lb = [0] * Dim  # 决策变量下界
        ub = [max(self.L)] * Dim  # 决策变量上界
        lbin = [1] * Dim  # 决策变量下边界（0表示不包含该变量的下边界，1表示包含）
        ubin = [1] * Dim  # 决策变量上边界（0表示不包含该变量的上边界，1表示包含）
        ea.Problem.__init__(self, name, M, maxormins, Dim, varTypes, lb, ub, lbin, ubin)
        # 调用父类构造方法完成实例化

    def aimFunc(self, pop):  # 目标函数及约束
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
        pop.CV = np.hstack(CV)


def GMRA_solve(problem):
    Encoding = 'RI'
    NIND = 100
    Field = ea.crtfld(Encoding, problem.varTypes, problem.ranges, problem.borders)
    population = ea.Population(Encoding, Field, NIND)
    myAlgorithm = ea.soea_DE_rand_1_L_templet(problem, population)
    myAlgorithm.MAXGEN = 500
    myAlgorithm.logTras = 0
    myAlgorithm.drawing = 0
    myAlgorithm.recOper.XOVR = 0.7  # 交叉概率
    myAlgorithm.mutOper.F = 0.5  # 变异概率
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
    L = [1500, 500, 1000, 2000, 500]
    La = [1050, 1000, 1250, 1000, 500, 1000, 500, 750, 800, 1250]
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
    nagent = Q.shape[0]
    nrole = Q.shape[1]
    print('Q=')
    printDMatrix(Q, nagent, nrole)
    problem = GMRA(Q, L, La)
    Encoding = 'RI'
    NIND = 200
    Field = ea.crtfld(Encoding, problem.varTypes, problem.ranges, problem.borders)
    population = ea.Population(Encoding, Field, NIND)
    myAlgorithm = ea.soea_DE_rand_1_L_templet(problem, population)
    myAlgorithm.MAXGEN = 500
    myAlgorithm.logTras = 0
    myAlgorithm.drawing = 1
    myAlgorithm.recOper.XOVR = 0.8  # 交叉概率
    myAlgorithm.mutOper.F = 0.5  # 变异概率
    [BestIndi, population] = myAlgorithm.run()
    BestIndi.save()
    print('SolutionTime =', int(round(myAlgorithm.passTime * 1000)), 'ms')
    if BestIndi.sizes != 0:
        print('最优的目标函数值为：%s' % BestIndi.ObjV[0][0])
        print('最优的控制变量值为：')
        printIMatrix(BestIndi.Phen[0, :], nagent, nrole)
    else:
        print('没找到可行解。')
