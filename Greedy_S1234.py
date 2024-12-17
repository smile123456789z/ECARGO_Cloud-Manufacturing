import numpy as np
from numpy.ma.extras import average
import time

class Greedy:
    def __init__(self, Q1, Q2, L, La, t, q, P, cycle_time, parallel_subtasks, sequential_subtasks, selective_subtasks, loop_subtasks):
        self.Q = Q1 / Q2
        self.Q1 = Q1
        self.Q2 = Q2
        self.L = L
        self.La = La
        self.t = t
        self.q = q
        self.m, self.n = Q1.shape
        self.S1 = parallel_subtasks
        self.S2 = sequential_subtasks
        self.S3 = selective_subtasks
        self.S4 = loop_subtasks
        self.c = cycle_time
        self.P = P # 选择结构的任务选择概率

    # 计算任务总完成时间
    def calculate_total_time(self, T):
        total_time = 0

        # 计算并行子任务中的一个任务路径的时间
        if self.S1:
            parallel_time = np.max(np.sum(self.Q2[:, self.S1] * T[:, self.S1],axis=0))
            total_time += parallel_time

        # 串行结构：累加串行子任务的完成时间
        if self.S2:
            sequential_time = np.sum(np.sum(self.Q2[:, self.S2] * T[:, self.S2], axis=0))
            total_time += sequential_time

        # 选择结构：子任务的平均时间
        if self.S3:
            selective_time = np.sum(np.sum(self.Q2[:, self.S3] * T[:, self.S3], axis=0)*self.P)
            total_time += selective_time

        # 循环结构：累加乘以循环时间
        if self.S4:
            loop_time = np.sum(self.Q2[:, self.S4] * T[:, self.S4]) * self.c  # 乘以循环时间
            total_time += loop_time

        return total_time

    def calculate_remain(self, T):
        T_remain = np.zeros([self.m, self.n])
        L_remain = self.L - np.sum(T, 0)
        La_remain = self.La - np.sum(T, 1)
        for i in range(self.m):
            for j in range(self.n):
                if self.Q1[i, j] <= self.q:
                    T_remain[i, j] = 0
                else:
                    T_remain[i, j] = min(L_remain[j], La_remain[i])

        return T_remain

    def check(self, T_remain, T, j):
        i = 0
        while np.sum(T[:, j]) < self.L[j] and np.sum(T_remain[:, j]) == 0:
            if T[i, j] != 0:
                index = np.where(self.Q2[:, j] < self.Q2[i, j])[0]
                i1 = index[np.argmax(self.Q1[index,j])]
                x = (self.L[j] - np.sum(T[:, j])) / (self.Q2[i, j] / self.Q2[i1, j] - 1)
                x = np.ceil(x)
                T[i, j] -= x
                T[i1, j] += self.L[j] - np.sum(T[:, j])
            i += 1
        return T

    def calculate_qualification(self,T):
        S = self.S1 + self.S2 + self.S4
        qual = 0
        if S:
            qual += np.sum(self.Q1[:,S] * T[:,S])/len(S)
        if self.S3:
            qual += np.sum(np.sum(self.Q1[:,self.S3] * T[:,self.S3], axis=0) * self.P)
        return qual


    def solve(self):
        time1 = time.time()
        # 记录指派结果
        T = np.zeros([self.m, self.n])
        # 不断更新解直到将任务全部分配完成
        for j in range(self.n):
            # 为任务 j 选择资格值最高的服务，按照资格值排序
            service_indices = np.argsort(-self.Q[:, j])
            for i in service_indices:
                T_remain = self.calculate_remain(T)
                if T_remain[i,j] <= 0:
                    continue  # 对下一个服务进行分配
                else:
                    T[i, j] += T_remain[i, j]
                # 检查时间约束
                completion_time = self.calculate_total_time(T)
                if completion_time > self.t:
                    T[i, j] = 0  # 回滚该任务分配
                    continue
            #T = self.check(T_remain,T,j)
        # 结果
        average_qualification = self.calculate_qualification(T)
        completion_time = self.calculate_total_time(T)
        time2 = time.time()
        solution_time = int(round((time2-time1) * 1000))
        return T, average_qualification, solution_time


# 示例
if __name__ == '__main__':
    L = [10] * 30
    La = [10, 20, 15, 10, 15, 10, 20, 20, 15, 30,
          15, 10, 15, 10, 25, 20, 30, 10, 20, 10,
          15, 20, 15, 25, 10, 10, 10, 25, 10, 20]
    Q1 = np.load('Q1.npy')  # 资质矩阵
    Q2 = np.load('Q2.npy')  # 时间矩阵
    parallel_subtasks = [2,3,4]
    selective_subtasks = [6,7,8]
    loop_subtasks = [10, 11, 12, 13]
    sequential_subtasks = list(range(30))
    S = parallel_subtasks+selective_subtasks+loop_subtasks
    for s in S:
        sequential_subtasks.remove(s)
    t = 2000  # 时间阈值
    q = 0.5  # 资质阈值
    P = [0.3,0.3,0.4]  # 选择结构任务的选择概率
    cycle_time = 2  # 循环结构的循环时间
    problem = Greedy(Q1, Q2, L, La, t, q, P, cycle_time, parallel_subtasks,sequential_subtasks,selective_subtasks,loop_subtasks)
    assignment, avg_qualification, SolutionTime = problem.solve()
    print("指派结果：", assignment)
    print("平均资质：", avg_qualification)
    print("计算时间：", SolutionTime,'ms')
    print(np.sum(assignment,axis=0))
    print(np.sum(assignment,axis=1))
