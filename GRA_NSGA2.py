# -*- coding: utf-8 -*-
"""多目标组合优化问题，采用NSGA2算法解决
组合优化中同时存在时间和成本两个指标，L是role的所需agent个数，现需要将role分配给多个agent，
一个agent只能分配一个role，一个role可以分配给L[role]个agent，求时间和成本效益最优的分配矩阵。
其中成本效益矩阵和时间效益矩阵采用随机数生成测试
L = [2, 3, 2, 2]
"""
import numpy as np
import geatpy as ea


class GMRAProblem(ea.Problem):  # 继承Problem父类

    def __init__(self, M, P, R, nrole, nagent, L, La):
        name = 'SCOSProblem'  # 初始化name（函数名称，可以随意设置）
        self.m = nagent
        self.n = nrole
        self.L = L
        self.La = La
        mn = self.m * self.n
        maxormins = [1, 1]  # 初始化maxormins（目标最小最大化标记列表，1：最小化该目标；-1：最大化该目标）
        varTypes = [1] * mn  # 初始化varTypes（决策变量的类型，元素为0表示对应的变量是连续的；1表示是离散的）
        lb = [0] * mn  # 决策变量下界
        ub = [100] * mn  # 决策变量上界
        lbin = [1] * mn  # 决策变量下边界（0表示不包含该变量的下边界，1表示包含）
        ubin = [1] * mn  # 决策变量上边界（0表示不包含该变量的上边界，1表示包含）
        # 调用父类构造方法完成实例化
        ea.Problem.__init__(self,
                            name,
                            M,
                            maxormins,
                            mn,
                            varTypes,
                            lb,
                            ub,
                            lbin,
                            ubin)
        # 添加几个属性来存储P、R
        self.P = P
        self.R = R

    def evalVars(self, Vars):  # 目标函数及约束
        x = Vars.astype(int)
        Agents = range(self.m)
        Roles = range(self.n)
        n = self.n
        Assignments = [i * n + j for i in Agents for j in Roles]
        f1 = np.sum([x[:, [index]] * self.P[int(index / n)][index % n] for index in Assignments], 0)
        f2 = np.sum([x[:, [index]] * self.R[int(index / n)][index % n] for index in Assignments], 0)
        # 采用可行性法则处理约束
        CV = []
        for j in Roles:
            CV.append(np.abs(np.sum([x[:, [i * n + j]] for i in Agents], 0) - self.L[j]))
        for i in Agents:
            CV.append(np.sum([x[:, [i * n + j]] for j in Roles], 0) - self.La[i])
        CV = np.hstack(CV)
        ObjV = np.hstack((f1, f2))
        return ObjV, CV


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


def Array_dup(array):
    n = array.shape[0]
    array_dup = []
    for i in range(n):
        nl = []
        for i1 in range(i + 1, n):
            if sum([abs(array[i, j] - array[i1, j]) for j in range(array.shape[1])]) != 0:
                nl.append(0)
            else:
                nl.append(1)
        if sum(nl) == 0:
            array_dup.append(array[i, :])
    return np.array(array_dup)


M = 2  # 目标函数个数
L = [10, 20, 15]
La = [5, 10, 5, 10, 10, 15]
Q1 = np.array([
    [0.65, 0.40, 0.58],
    [0.44, 0.38, 0.46],
    [0.75, 0.80, 0.68],
    [0.56, 0.35, 0.45],
    [0.62, 0.50, 0.46],
    [0.94, 0.55, 0.60],
])
Q2 = np.array([
    [0.50, 0.63, 0.45],
    [0.84, 0.70, 0.89],
    [0.43, 0.46, 0.58],
    [0.70, 0.92, 0.55],
    [0.60, 0.42, 0.60],
    [0.45, 0.75, 0.65],
])
w1 = 0.7
w2 = 0.3
nagent = Q1.shape[0]
nrole = Q1.shape[1]
print('Q1=')
printDMatrix(Q1, nagent, nrole)
print('Q2=')
printDMatrix(Q2, nagent, nrole)

problem = GMRAProblem(M, Q1, Q2, nrole, nagent, L, La)
# 构建算法
nind = 100
maxgen = 500
myAlgorithm = ea.moea_NSGA2_templet(
    problem,
    ea.Population(Encoding='BG', NIND=nind),
    MAXGEN=maxgen,  # 最大进化代数
    logTras=1)  # 表示每隔多少代记录一次日志信息，0表示不记录。
myAlgorithm.drawing = 1
#myAlgorithm.recOper.XOVR = 0.95  # 交叉概率
#myAlgorithm.mutOper.Pm = 0.05  # 变异概率
# 求解
res = ea.optimize(myAlgorithm,
                  verbose=False,
                  drawing=1,
                  outputMsg=True,
                  drawLog=False,
                  saveFlag=False)

Vars = Array_dup(res['Vars'])
ObjV = Array_dup(res['ObjV'])
CV = Array_dup(res['CV'])
for i in range(Vars.shape[0]):
    T = Vars[i, :]
    print('Vars', i, ':')
    printIMatrix(T, nagent, nrole)

print('ObjV:')
print(ObjV)
print('CV:')
print(CV)

wObjV = w1*ObjV[:, 0] + w2*ObjV[:, 1]
wObjV = wObjV.T
min_index = np.argmin(wObjV)
minVar = Vars[min_index, :]


print('wObjV:')
print(wObjV)
print('Min_ObjV:', wObjV[min_index])
print('Min_Var:')
printIMatrix(minVar, nagent, nrole)
print('time:', res['executeTime'])



"""[NDSet, population] = myAlgorithm.run()
NDSet.save()
print('用时：%s 秒' % myAlgorithm.passTime)
print('非支配个体数：%d 个' % NDSet.sizes) if NDSet.sizes != 0 else print('没有找到可行解！')
if myAlgorithm.log is not None and NDSet.sizes != 0:
    print('GD', myAlgorithm.log['gd'][-1])
    print('IGD', myAlgorithm.log['igd'][-1])
    print('HV', myAlgorithm.log['hv'][-1])
    print('Spacing', myAlgorithm.log['spacing'][-1])"""
