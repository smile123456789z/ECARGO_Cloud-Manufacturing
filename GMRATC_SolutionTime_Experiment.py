# 开发者：欧阳利鑫
# 开发时间：2023/12/21 19:51

import GA_S3
import GMRATC_S3
import GMRA_q
import numpy as np
import random as rd
import matplotlib.pyplot as plt
import pandas as pd

magent = range(8, 32, 2)
n = 6
group_num = 50
q = 0.5
objective_value = np.zeros((group_num, 2))
SolutionTime = np.zeros((group_num, 2))
objective_value_mean = np.zeros((len(magent), 2))
SolutionTime_mean = np.zeros((len(magent), 2))
precise = np.zeros((len(magent), 2))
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
        ori_GMRA_T, _, _ = GMRA_q.GMRA(Q1, L, La, q).GMRA_solve()
        GMRA_T = np.array([[ori_GMRA_T[i1 * n + j] for j in range(n)] for i1 in range(m)])
        # t = np.max(np.sum(Q2 * GMRA_T, 0))  # S1
        # t = np.sum(Q2 * GMRA_T)  # S2
        p = np.random.randint(low=1, high=10, size=n, dtype='int')
        p = p/np.sum(p)  # 选择模式子任务概率
        t = np.sum(np.sum(Q2 * GMRA_T, 0) * p)  # S3
        # c = rd.randint(1, 5)  # 循环模式循环时间
        # t = np.sum(GMRA_T * Q2) * c  # S4
        # CBC求解
        ori_GMRATC_T, objective_value[i, 0], SolutionTime[i, 0] = GMRATC_S3.GMRA(Q1, Q2, L, La, t, p, q).GMRA_solve()
        SolutionTime[i, 0] = int(round(SolutionTime[i, 0] * 1000))
        # GA求解
        GMRA_NSGA = GA_S3.GMRA(Q1, Q2, L, La, p, t, num_individuals=100, num_generations=500, mutation_rate=0.1, cross_rate=0.7)
        BestIndi, objective_value[i, 1], SolutionTime[i, 1] = GMRA_NSGA.genetic_algorithm()
    index = int(m / 2 - 4)
    # 精度
    precise[index, 0] = 1
    precise[index, 1] = np.mean(objective_value[:, 1] / objective_value[:, 0])
    objective_value_mean[index, :] = np.mean(objective_value, axis=0)
    SolutionTime_mean[index, :] = np.mean(SolutionTime, axis=0)
df1 = pd.DataFrame(SolutionTime_mean, columns=['CBC', 'GA'])
df2 = pd.DataFrame(precise, columns=['CBC', 'GA'])
df1.to_csv('SolutionTime_Comparison_S3.csv')
df2.to_csv('Precise_Comparison_S3.csv')
plt.figure()
ax1 = plt.subplot(1, 2, 1)
plt.plot(magent, SolutionTime_mean[:, 0], marker='*')
plt.plot(magent, SolutionTime_mean[:, 1], marker='o')
plt.xlabel('m')
plt.ylabel('time(ms)')
plt.legend(['proposed approach', 'GA approach'])
ax2 = plt.subplot(1, 2, 2)
plt.plot(magent, precise[:, 0], marker='*')
plt.plot(magent, precise[:, 1], marker='o')
plt.xlabel('m')
plt.ylabel('precise')
plt.legend(['proposed approach', 'GA approach'])
plt.savefig('Comparison pulp and GA S3.png')
plt.show()  # 显示图形
