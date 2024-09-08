import numpy as np


class Greedy:
    def __init__(self, Q1, Q2, L, La, t, q):
        self.Q = Q1 / Q2
        self.Q1 = Q1
        self.Q2 = Q2
        self.L = L
        self.La = La
        self.t = t
        self.q = q
        self.m, self.n = Q1.shape

    def calculate_remain(self, assignment):
        assignment_remain = np.zeros([self.m, self.n])
        L_remain = self.L - np.sum(assignment, 0)
        t_remain = self.t - np.sum(assignment * self.Q2, 0)
        La_remain = self.La - np.sum(assignment, 1)
        for i in range(self.m):
            for j in range(self.n):
                if self.Q1[i, j] <= self.q:
                    assignment_remain[i, j] = 0
                else:
                    assignment_t = int(t_remain[j] / self.Q2[i, j])
                    assignment_remain[i, j] = min(L_remain[j], La_remain[i], assignment_t)
        return assignment_remain

    def check(self, assignment_remain, assignment):
        for j in range(self.n):
            i = 0
            while np.sum(assignment[:, j]) < self.L[j] and np.sum(assignment_remain[:, j]) == 0:
                if assignment[i, j] != 0:
                    index = np.where(self.Q2[:, j] < self.Q2[i, j])[0]
                    i1 = index[np.argmax(self.Q1[index,j])]
                    x = (self.L[j] - np.sum(assignment[:, j])) / (self.Q2[i, j] / self.Q2[i1, j] - 1)
                    x = np.ceil(x)
                    assignment[i, j] -= x
                    assignment[i1, j] += self.L[j] - np.sum(assignment[:, j])
                i += 1
        return assignment

    def solve(self):
        # 记录指派结果
        assignment = np.zeros([self.m, self.n])
        # 不断更新解直到将任务全部分配完成
        while np.any(np.sum(assignment, axis=0) < self.L):
            assignment_remain = self.calculate_remain(assignment)
            max_index = np.argmax(self.Q * assignment_remain)
            unravel_max_index = np.unravel_index(max_index, assignment_remain.shape)
            i = unravel_max_index[0]
            j = unravel_max_index[1]
            assignment[i, j] += assignment_remain[i, j]
            assignment = self.check(assignment_remain, assignment)
        # 结果
        cost = np.sum(assignment * self.Q1)/self.n
        time = np.sum(assignment * self.Q2, axis=0)
        return assignment, cost, time


# 示例
if __name__ == '__main__':
    L = [1500, 500, 1000, 2000, 500]
    La = [1750, 2000, 1250, 2000, 2500]
    Q1 = np.array([
        [0.55, 0.97, 0.69, 0.43, 0.65],
        [0.40, 0.71, 0.60, 0.74, 0.91],
        [0.71, 0.80, 0.66, 0.57, 0.69],
        [0.59, 0.40, 0.87, 0.97, 0.74],
        [0.91, 0.70, 0.73, 0.48, 0.60],
    ])  # 资质矩阵
    Q2 = np.array([
        [6.29, 10.88, 7.89, 5.52, 6.50],
        [4.82, 5.73, 6.86, 8.05, 9.75],
        [7.29, 8.35, 4.79, 5.83, 6.22],
        [7.64, 5.85, 8.21, 11.82, 9.34],
        [10.23, 7.61, 8.69, 5.54, 7.27],
    ])  # 时间矩阵
    t = 16000  # 时间阈值
    q = 0.5  # 资质阈值
    problem = Greedy(Q1, Q2, L, La, t, q)
    assignment, total_cost, total_time = problem.solve()
    print("指派结果：", assignment)
    print("总成本：", total_cost)
    print("总时间：", total_time)
