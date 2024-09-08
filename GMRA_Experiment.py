# 开发者：欧阳利鑫
# 开发时间：2023/11/16 17:04
#import GMRATC_S1 as S1
#import GMRATC_S2 as S2
#import GMRATC_S3 as S3
import GMRATC_S4 as S4
import GMRA_q
import numpy as np
import random as rd
import pandas as pd
import matplotlib.pyplot as plt

magent = range(20, 220, 20)
group_num = 50
k_list = [3, 5]
q = 0.5
objective_value = np.zeros(group_num)
SolutionTime = np.zeros(group_num)
# objective_value_mean = np.zeros(len(magent))
SolutionTime_indi = np.zeros((len(magent), 6))
L = [[0, 1, 2], [3, 4, 5]]
for k, l in zip(k_list, range(2)):
    for m in magent:
        for i in range(group_num):
            n = np.around(m / k).astype(int)
            Q1 = (np.random.randn(m, n) + 7) / 10
            for i_index in range(m):
                for j_index in range(n):
                    if Q1[i_index, j_index] <= 0 or Q1[i_index, j_index] >= 1:
                        Q1[i_index, j_index] = rd.uniform(0, 1)
            Q2 = Q1 * 10 + np.random.randn(m, n)
            La = np.random.randint(low=1, high=5, size=m, dtype='int')
            L = np.random.randint(low=1, high=sum(La) / n, size=n, dtype='int')
            ori_GMRA_T, _, _ = GMRA_q.GMRA(Q1, L, La, q).GMRA_solve()
            GMRA_T = np.array([[ori_GMRA_T[i1 * n + j] for j in range(n)] for i1 in range(m)])
            # t = np.max(np.sum(Q2 * GMRA_T, 0)) # S1
            # t = np.sum(Q2 * GMRA_T)  # S2
            # p = np.random.randint(low=1, high=10, size=n, dtype='int')
            # p = p/np.sum(p)  # 选择模式子任务概率
            # t = np.sum(np.sum(Q2 * GMRA_T, 0) * p)  # S3
            c = rd.randint(1,5)  # 循环模式循环时间
            t = np.sum(GMRA_T*Q2) * c  # S4
            ori_S_T, objective_value[i], SolutionTime[i] = S4.GMRA(Q1, Q2, L, La, t, c, q).GMRA_solve()
            SolutionTime[i] = int(round(SolutionTime[i] * 1000))
        index = int(m / 20 - 1)
        # objective_value_mean[index, :] = np.mean(objective_value, axis=0)
        SolutionTime_indi[index, l*(l+2)] = np.max(SolutionTime)
        SolutionTime_indi[index, l*(l+2)+1] = np.mean(SolutionTime)
        SolutionTime_indi[index, l*(l+2)+2] = np.min(SolutionTime)
df1 = pd.DataFrame(SolutionTime_indi, columns=['k=3 Max', 'k=3 Mean', 'k=3 Min', 'k=5 Max', 'k=5 Mean', 'k=5 Min'])
df1.to_csv('S4_solutionTime.csv')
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
plt.savefig('S4 Performance analysis.png')
plt.show()  # 显示图形
