# 开发者：欧阳利鑫
# 开发时间：2023/11/16 17:04
#import GMRATC_S1 as S1
#import GMRATC_S2 as S2
#import GMRATC_S3 as S3
from random import random

import GMRATC_S1234
import GMRA_q
import numpy as np
import random as rd
import pandas as pd
import matplotlib.pyplot as plt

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

magent = range(20, 220, 20)
group_num = 50
k_list = [3, 5]
q = 0.5
objective_value = np.zeros(group_num)
SolutionTime = np.zeros(group_num)
# objective_value_mean = np.zeros(len(magent))
SolutionTime_indi = np.zeros((len(magent), 6))
for k, l in zip(k_list, range(2)):
    for m in magent:
        for i in range(group_num):
            n = int(np.around(m / k))
            Q1 = (np.random.randn(m, n) + 7) / 10
            for i_index in range(m):
                for j_index in range(n):
                    if Q1[i_index, j_index] <= 0 or Q1[i_index, j_index] >= 1:
                        Q1[i_index, j_index] = rd.uniform(0, 1)
            Q2 = Q1 * 10 + np.random.randn(m, n)
            La = np.random.randint(low=2, high=10, size=m, dtype='int')
            L = np.random.randint(low=1, high=np.sum(La) / n, size=n, dtype='int')
            J1 = []
            J2 = []
            J3 = []
            J4 = []
            k = n
            i=0
            for J in J1,J3,J4:
                i += 2
                if i <= n-2:
                    J = [i,i+1]
                    k -= 2
            J2 = J1+J3+J4



            P = np.random.randint(low=1, high=10, size=len(J3), dtype='int')
            P = P / np.sum(P)  # 选择模式子任务概率
            c = rd.randint(1, 5)  # 循环模式循环时间
            GMRA_T, _, _ = GMRA_q.GMRA(Q1, L, La, q).GMRA_solve()
            t = calculate_total_time(GMRA_T, Q2, J1, J2, J3, J4, c, P)
            T, objective_value[i, 0], SolutionTime[i, 0] = GMRATC_S1234.GMRA(Q1, Q2, L, La, t, q, P, c, J1,
                                                                                        J2, J3, J4).GMRA_solve()
        index = int(m / 20 - 1)
        # objective_value_mean[index, :] = np.mean(objective_value, axis=0)
        SolutionTime_indi[index, l*(l+2)] = np.max(SolutionTime)
        SolutionTime_indi[index, l*(l+2)+1] = np.mean(SolutionTime)
        SolutionTime_indi[index, l*(l+2)+2] = np.min(SolutionTime)
df1 = pd.DataFrame(SolutionTime_indi, columns=['k=3 Max', 'k=3 Mean', 'k=3 Min', 'k=5 Max', 'k=5 Mean', 'k=5 Min'])
df1.to_csv('S1234_solutionTime.csv')
plt.figure()
ax1 = plt.subplot(1, 2, 1)
plt.plot(magent, SolutionTime_indi[:, 0], marker='o')
plt.plot(magent, SolutionTime_indi[:, 1], marker='*')
plt.plot(magent, SolutionTime_indi[:, 2], marker='x')
plt.xlabel('m')
plt.ylabel('time(ms)')
plt.legend(['maximum', 'average', 'minimum'])
ax2 = plt.subplot(1, 2, 2)
plt.plot(magent, SolutionTime_indi[:, 3], marker='o')
plt.plot(magent, SolutionTime_indi[:, 4], marker='*')
plt.plot(magent, SolutionTime_indi[:, 5], marker='x')
plt.xlabel('m')
plt.ylabel('time(ms)')
plt.legend(['maximum', 'average', 'minimum'])
plt.savefig('S1234 Performance analysis.png')
plt.show()  # 显示图形
