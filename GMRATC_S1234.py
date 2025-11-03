import numpy as np
import pandas as pd
import pulp
import GMRA_q
import random as rd


class GMRA:
    def __init__(self, Q1, Q2, L, La, t, q, P, cycle_time, parallel_subtasks, sequential_subtasks, selective_subtasks, loop_subtasks):
        self.Q1 = Q1
        self.Q2 = Q2
        self.L = L
        self.La = La
        self.t = t
        self.q = q
        self.m, self.n = Q1.shape
        self.J1 = parallel_subtasks
        self.J2 = sequential_subtasks
        self.J3 = selective_subtasks
        self.J4 = loop_subtasks
        self.c = cycle_time
        self.P = P  # 选择结构的任务选择概率

    # 计算任务总完成时间
    def calculate_total_time(self, T):
        total_time = np.zeros(len(self.J1))

        # 计算并行子任务中的一个任务路径的时间
        if self.J1:
            for j,j1 in enumerate(self.J1):
                parallel_time = np.sum(self.Q2[:, j1] * T[:, j1], axis=0)
                total_time[j] += parallel_time

        # 串行结构：累加串行子任务的完成时间
        if self.J2:
            sequential_time = np.sum(np.sum(self.Q2[:, self.J2] * T[:, self.J2], axis=0))
            total_time += sequential_time

        # 选择结构：子任务的平均时间
        if self.J3:
            selective_time = np.sum(np.sum(self.Q2[:, self.J3] * T[:, self.J3], axis=0) * self.P)
            total_time += selective_time

        # 循环结构：累加乘以循环时间
        if self.J4:
            loop_time = np.sum(self.Q2[:, self.J4] * T[:, self.J4]) * self.c  # 乘以循环时间
            total_time += loop_time
        return total_time

    def GMRA_solve(self):
        magent = range(self.m)
        nrole = range(self.n)
        # 定义问题
        PB = pulp.LpProblem("GRA_Problem", sense=pulp.LpMaximize)
        # 定义变量
        x_ij = pulp.LpVariable.dict("x_ij", (magent, nrole), cat='Integer', lowBound=0)
        # 目标函数
        J = self.J1 + self.J2 + self.J4
        PB += pulp.lpSum(pulp.lpSum(self.Q1[i, j] * x_ij[i, j] for i in magent) for j in J) / len(J) + pulp.lpSum(pulp.lpSum(self.Q1[i,j3] * x_ij[i,j3] for i in magent)*self.P[j] for j,j3 in enumerate(self.J3))
        # 约束条件
        for j1 in self.J1:
            PB += (pulp.lpSum(self.Q2[i, j1] * x_ij[i, j1] for i in magent) + pulp.lpSum(
                pulp.lpSum(self.Q2[i, j2] * x_ij[i, j2] for i in magent) for j2 in self.J2)
                   + pulp.lpSum(pulp.lpSum(self.Q2[i,j3] * x_ij[i,j3] for i in magent) * self.P[j] for j,j3 in enumerate(self.J3))
                   + pulp.lpSum(pulp.lpSum(self.Q2[i,j4] * x_ij[i,j4] for i in magent) for j4 in self.J4) * self.c<= self.t)
        for j in nrole:
            PB += pulp.lpSum(x_ij[i, j] for i in magent) == self.L[j]
        for i in magent:
            PB += pulp.lpSum(x_ij[i, j] for j in nrole) <= self.La[i]
            for j in nrole:
                PB += self.Q1[i, j] * x_ij[i, j] >= self.q * x_ij[i, j]

        solver = pulp.GUROBI()
        #PB.writeLP('S1234')
        PB.solve(solver)
        # 提取结果
        T = np.zeros((self.m, self.n))  # 初始化结果数组
        for i in magent:
            for j in nrole:
                T[i][j] = x_ij[i, j].varValue  # 按照原始顺序提取变量值
        completion_time = max(self.calculate_total_time(T))
        solutiontime = int(round(PB.solutionTime * 1000))
        return T, pulp.value(PB.objective), completion_time, solutiontime




def printDMatrix(x, m, n):
    txt = "{:.2f}"
    for i in range(m):
        for j in range(n):
            print(txt.format(np.abs(x[i, j])), " ", end='')
        print()



if __name__ == '__main__':
    L = [10] * 30
    La = [10, 20, 15, 10, 15, 10, 20, 20, 15, 30,
          15, 10, 15, 10, 25, 20, 30, 10, 20, 10,
          15, 20, 15, 25, 10, 10, 10, 25, 10, 20]
    L = L
    La = La
    Q1 = np.load('Q1.npy')  # 资质矩阵
    Q2 = np.load('Q2.npy')  # 时间矩阵
    t = 2000  # 时间阈值
    q = 0.5  # 资质阈值
    P = [0.3, 0.3, 0.4]  # 选择结构任务的选择概率
    cycle_time = 2  # 循环结构的循环时间
    parallel_subtasks = [2, 3, 4]
    selective_subtasks = [6, 7, 8]
    loop_subtasks = [10, 11, 12, 13]
    sequential_subtasks = list(range(30))
    S = parallel_subtasks + selective_subtasks + loop_subtasks
    for s in S:
        sequential_subtasks.remove(s)
    m = Q1.shape[0]
    n = Q1.shape[1]
    GRA_Problem = GMRA(Q1, Q2, L, La, t, q, P, cycle_time, parallel_subtasks,sequential_subtasks,selective_subtasks,loop_subtasks)
    T, objective_value, completion_time, SolutionTime = GRA_Problem.GMRA_solve()
    pd.DataFrame(T).to_csv('SCOS1234_T.csv')
    print("Q1 = ")
    printDMatrix(Q1, m, n)
    print("Q2 = ")
    printDMatrix(Q2, m, n)
    print("T = ")
    printDMatrix(T, m, n)
    print("Average GMRA =", objective_value)
    print("Completion Time =", completion_time)
    print("Solution Time = ", SolutionTime, 'ms')
