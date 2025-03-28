# 开发者：欧阳利鑫
# 开发时间：2023/12/21 19:51

import NSGA2_S1234
import GMRATC_S1234
import Greedy_S1234
import GMRA_q
import numpy as np
import random as rd
import matplotlib.pyplot as plt
import pandas as pd

# 计算任务总完成时间
def calculate_total_time(T,Q2,J1,J2,J3,J4,c,P):
    total_time = 0

    # 计算并行子任务中的一个任务路径的时间
    if J1:
        parallel_time = np.max(np.sum(Q2[:, J1] * T[:, J1], axis=0))
        total_time += parallel_time

    # 串行结构：累加串行子任务的完成时间
    if J2:
        sequential_time = np.sum(np.sum(Q2[:, J2] * T[:, J2], axis=0))
        total_time += sequential_time

    # 选择结构：子任务的平均时间
    if J3:
        selective_time = np.sum(np.sum(Q2[:, J3] * T[:, J3], axis=0) * P)
        total_time += selective_time

    # 循环结构：累加乘以循环时间
    if J4:
        loop_time = np.sum(Q2[:, J4] * T[:, J4]) * c  # 乘以循环时间
        total_time += loop_time

    return total_time

magent = range(8, 32, 2)
n = 10
group_num = 50
q = 0.5
objective_value = np.zeros((group_num, 3))
SolutionTime = np.zeros((group_num, 3))
objective_value_mean = np.zeros((len(magent), 3))
SolutionTime_mean = np.zeros((len(magent), 3))
precise = np.zeros((len(magent), 3))
for m in magent:
    for i in range(group_num):
        # 参数设置
        Q1 = (np.random.randn(m, n) + 7) / 10
        for i_index in range(m):
            for j_index in range(n):
                if Q1[i_index, j_index] <= 0 or Q1[i_index, j_index] >= 1:
                    Q1[i_index, j_index] = rd.uniform(0, 1)
        Q2 = Q1 * 10 + np.random.randn(m, n)
        La = np.random.randint(low=2, high=10, size=m, dtype='int')
        L = np.random.randint(low=1, high=np.sum(La) / n, size=n, dtype='int')
        J1 = [1,2]
        J2 = [0,3,6,9]
        J3 = [4,5]
        J4 = [7,8]
        P = np.random.randint(low=1, high=10, size=len(J3), dtype='int')
        P = P / np.sum(P)  # 选择模式子任务概率
        c = rd.randint(1, 5)  # 循环模式循环时间
        GMRA_T, _, _ = GMRA_q.GMRA(Q1, L, La, q).GMRA_solve()
        t = calculate_total_time(GMRA_T,Q2,J1,J2,J3,J4,c,P)
        # gurobi求解
        ori_GMRATC_T, objective_value[i, 0], SolutionTime[i, 0] = GMRATC_S1234.GMRA(Q1, Q2, L, La, t, q, P, c, J1, J2, J3, J4).GMRA_solve()
        # NSGA2求解
        GMRA_NSGA = NSGA2_S1234.NSGA2(Q1, Q2, L, La, t, q, P, c, J1, J2, J3, J4)
        _, objective_value[i, 1], SolutionTime[i, 1] = GMRA_NSGA.run()
        # 贪婪求解
        _,objective_value[i, 2], SolutionTime[i, 2] = Greedy_S1234.Greedy(Q1, Q2, L, La, t, q, P, c, J1, J2, J3, J4).solve()
    index = int(m / 2 - 4)
    # 精度
    precise[index, 0] = 1
    precise[index, 1] = np.mean(objective_value[:, 1] / objective_value[:, 0])
    precise[index, 2] = np.mean(objective_value[:, 2] / objective_value[:, 0])
    objective_value_mean[index, :] = np.mean(objective_value, axis=0)
    SolutionTime_mean[index, :] = np.mean(SolutionTime, axis=0)
df1 = pd.DataFrame(SolutionTime_mean, columns=['GUROBI', 'NSGA2', 'Greedy'])
df2 = pd.DataFrame(precise, columns=['GUROBI', 'NSGA2', 'Greedy'])
df1.to_csv('SolutionTime_Comparison_S1234.csv')
df2.to_csv('Precise_Comparison_S1234.csv')
plt.figure()
ax1 = plt.subplot(1, 2, 1)
plt.plot(magent, SolutionTime_mean[:, 0], marker='*')
plt.plot(magent, SolutionTime_mean[:, 1], marker='o')
plt.xlabel('m')
plt.ylabel('time(ms)')
plt.legend(['proposed approach', 'NSGA2 approach', 'Greedy approach'])
ax2 = plt.subplot(1, 2, 2)
plt.plot(magent, precise[:, 0], marker='*')
plt.plot(magent, precise[:, 1], marker='o')
plt.xlabel('m')
plt.ylabel('precise')
plt.legend(['proposed approach', 'NSGA2 approach', 'Greedy approach'])
#plt.savefig('Comparison pulp and GA S1234.png')
plt.show()  # 显示图形
