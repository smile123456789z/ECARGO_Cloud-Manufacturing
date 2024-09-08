# 开发者：欧阳利鑫
# 开发时间：2023/12/22 13:43
import numpy as np
import GMRATC_S1 as S1
import GMRATC_S2 as S2
import GMRATC_S3 as S3
import GMRATC_S4 as S4
import matplotlib.pyplot as plt
import pandas as pd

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
q = 0.5  # 资质阈值
m = Q1.shape[0]
n = Q1.shape[1]
p = [0.25, 0.2, 0.1, 0.15, 0.3]
c = 2
t = range(7000, 15100, 100)  # 时间阈值
T = []
ObjV = []
Solutiontime = []
for i in t:
    GRATC = S3.GMRA(Q1, Q2, L, La, i, p, q)
    oriT, Objective, PassTime = GRATC.GMRA_solve()
    T.append(oriT)
    ObjV.append(Objective)
    Solutiontime.append(PassTime)
df = pd.DataFrame(np.array([t, ObjV]).T, columns=['t', 'ObjV'])
df = df.assign(derivative=df.diff().eval('ObjV/t'))
plt.figure()
ax1 = plt.subplot(1,2,1)
plt.plot(df['t'], df['ObjV'])
plt.xlabel('t')
plt.ylabel('objective value')
ax2 = plt.subplot(1,2,2)
plt.plot(df['t'], df['derivative'])
plt.xlabel('t')
plt.ylabel('derivative')
plt.subplots_adjust(left=0.125, bottom=0.1, right=0.9, top=0.9, wspace=0.2, hspace=0.35)
plt.savefig('S3 Time Constraint Experiment.png')
plt.show()
