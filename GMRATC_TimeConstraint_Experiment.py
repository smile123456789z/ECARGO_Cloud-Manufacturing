# 开发者：欧阳利鑫
# 开发时间：2023/12/22 13:43
import numpy as np
import GMRATC_S1 as S1
import GMRATC_S2 as S2
import GMRATC_S3 as S3
import GMRATC_S4 as S4
import GMRATC_S1234 as S1234
import matplotlib.pyplot as plt
import pandas as pd

L = [10] * 30
La = [10, 20, 15, 10, 15, 10, 20, 20, 15, 30,
      15, 10, 15, 10, 25, 20, 30, 10, 20, 10,
      15, 20, 15, 25, 10, 10, 10, 25, 10, 20]
L = L
La = La
Q1 = np.load('Q1.npy')  # 资质矩阵
Q2 = np.load('Q2.npy')  # 时间矩阵
t = range(2000, 3000, 50)  # 时间阈值
q = 0.5  # 资质阈值
P = [0.3, 0.3, 0.4]  # 选择结构任务的选择概率
cycle_time = 2  # 循环结构的循环时间
parallel_subtasks = [2, 3, 4]
selective_subtasks = [6, 7, 8]
loop_subtasks = [10, 11, 12, 13]
S = parallel_subtasks + selective_subtasks + loop_subtasks
sequential_subtasks = [j for j in range(30) if j not in S]
T = []
ObjV = []
Solutiontime = []
for i in t:
    GMRATC = S1234.GMRA(Q1, Q2, L, La, i, q, P, cycle_time, parallel_subtasks,sequential_subtasks,selective_subtasks,loop_subtasks)
    oriT, Objective, _, PassTime = GMRATC.GMRA_solve()
    T.append(oriT)
    ObjV.append(Objective)
    Solutiontime.append(PassTime)
df = pd.DataFrame(np.array([t, ObjV]).T, columns=['t', 'ObjV'])
df = df.assign(derivative=df.diff().eval('ObjV/t'))
plt.figure(figsize=(14,6))
plt.rcParams.update({'font.size': 14})
ax1 = plt.subplot(1,2,1)
plt.plot(df['t'], df['ObjV'], marker='o', linewidth=2)
plt.xlabel('t')
plt.ylabel('Objective Value')
ax2 = plt.subplot(1,2,2)
plt.plot(df['t'], df['derivative'], marker='o', linewidth=2)
plt.xlabel('t')
plt.ylabel('Derivative')
plt.subplots_adjust(left=0.125, bottom=0.1, right=0.9, top=0.9, wspace=0.3, hspace=0.35)
plt.savefig('S1234 Time Constraint Experiment.png')
plt.show()
