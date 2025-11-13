# 开发者：欧阳利鑫
# 开发时间：2023/12/21 19:51

import NSGA2_S1234
import GMRATC_S1234
import GMRATC_S1
import GMRATC_S2
import GMRATC_S3
import GMRATC_S4
import Greedy_S1234
import GMRA_q
import numpy as np
import random as rd
import matplotlib.pyplot as plt
import pandas as pd

from Greedy_S1234 import Greedy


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

m = 8
n = 10
group_num = 50
q = 0.5
objective_value = np.zeros((group_num, 2))
# 用于最后的统计检验（我们将在每个 m 下运行检验）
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
    P = np.random.randint(low=1, high=10, size=n, dtype='int')
    P = P / np.sum(P)  # 选择模式子任务概率
    c = rd.randint(1, 5)  # 循环模式循环时间
    GMRA_T, _, _ = GMRA_q.GMRA(Q1, L, La, q).GMRA_solve()
    t = calculate_total_time(GMRA_T,Q2,[],[],[],list(range(n)),c,P)*0.9
    # GMRA有t求解
    #_, objective_value[i, 0],_,_ = GMRATC_S1234.GMRA(Q1, Q2, L, La, t, q, P, c, J1, J2, J3, J4).GMRA_solve()
    _, objective_value[i, 0], _ = GMRATC_S4.GMRA(Q1, Q2, L, La, t, c, q).GMRA_solve()
    # GMRA无t求解
    #_, objective_value[i, 1], _, _ = GMRATC_S1234.GMRA(Q1, Q2, L, La, 1000000, q, P, c, J1, J2, J3,J4).GMRA_solve()
    _, objective_value[i, 1], _ = GMRATC_S4.GMRA(Q1, Q2, L, La, 10000000, c, q).GMRA_solve()

from scipy.stats import ttest_rel, f
print('有t约束 vs 无t约束')
T_result = ttest_rel(objective_value[:,0], objective_value[:,1])
print(f't检验p值：{T_result.pvalue}')

# 计算组内样本方差
GMRA_t_var = np.var(objective_value[:,0], ddof=1)
GMRA_var = np.var(objective_value[:,1], ddof=1)
# 计算统计量F
F = GMRA_t_var / GMRA_var
# 计算自由度
df = group_num - 1
# 计算p值
p_value = 1 - 2 * abs(0.5 - f.cdf(F, df, df))
print(f'F检验p值：{p_value}')
