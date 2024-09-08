# 开发者：欧阳利鑫
# 开发时间：2023/9/15 22:25
import numpy as np
import geatpy as ea


class MyProblem(ea.Problem):
    def __init__(self):
        name = 'MyProblem'
        M = 1
        maxormins = [1]
        Dim = 2
        varTypes = [0] * Dim
        lb = [0] * Dim
        ub = [100] * Dim
        lbin = [1] * Dim
        ubin = [1] * Dim
        ea.Problem.__init__(self, name, M, maxormins, Dim, varTypes, lb, ub, lbin, ubin)

    def aimFunc(self, pop):
        x1 = pop.Phen[:, [0]]
        x2 = pop.Phen[:, [1]]
        pop.ObjV = x1 ** 2 + x2 ** 2 + 2 * x1 * x2 + 2 * x1 + 6 * x2
        CV = [x1 + x2 - 4, -x1 + x2 - 2]
        pop.CV = np.hstack(CV)


problem = MyProblem()
Encoding = 'RI'
NIND = 100
Field = ea.crtfld(Encoding, problem.varTypes, problem.ranges, problem.borders)
population = ea.Population(Encoding, Field, NIND)
myAlgorithm = ea.soea_DE_rand_1_L_templet(problem, population)
myAlgorithm.MAXGEN = 500
myAlgorithm.logTras = 0
myAlgorithm.drawing = 1
myAlgorithm.recOper.XOVR = 0.7  # 交叉概率
myAlgorithm.mutOper.F = 0.5  # 变异概率
[BestIndi, population] = myAlgorithm.run()
BestIndi.save()
print('SolutionTim =', myAlgorithm.passTime)
if BestIndi.sizes != 0:
    print('最优的目标函数值为：%s' % BestIndi.ObjV[0][0])
    print('最优解的决策变量值为：', BestIndi.Phen[0, :])

else:
    print('没找到可行解。')
