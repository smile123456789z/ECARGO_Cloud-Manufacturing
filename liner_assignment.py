# 开发者：欧阳利鑫
# 开发时间：2023/9/22 20:57
import pulp
import numpy as np

import pulp

# 目标函数的系数
z = [6, 3]
# 约束
a = [[3, 9], [5, 5], [9, 3]]
b = [48, 50, 80]
# 确定最大化最小化问题，最大化只要把Min改成Max即可
m = pulp.LpProblem(sense=pulp.LpMaximize)
# 定义三个变量放到列表中
x = [pulp.LpVariable(f'x{i}', lowBound=0) for i in [1, 2]]
# 定义目标函数，lpDot可以将两个列表的对应位相乘再加和
# 相当于z[0]*x[0]+z[1]*x[0]+z[2]*x[2]
m += pulp.lpDot(z, x)

# 设置约束条件
for i in range(len(a)):
    m += (pulp.lpDot(a[i], x) <= b[i])
# 求解
m.solve()
# 输出结果
print(f'优化结果：{pulp.value(m.objective)}')
print(f'参数取值：{[pulp.value(var) for var in x]}')

