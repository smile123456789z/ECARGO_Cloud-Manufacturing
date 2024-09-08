# 开发者：欧阳利鑫
# 开发时间：2023/10/19 16:25
import GMRATC_S1234
import numpy as np
import pandas as pd
m = 30
n = 30
Q1 = np.around((np.random.randn(m, n) + 7) / 10, 2)
Q2 = np.around(Q1 * 10 + np.random.randn(m, n), 2)
np.save('Q1.npy', Q1)
np.save('Q2.npy', Q2)
Q1 = pd.DataFrame(Q1)
Q2 = pd.DataFrame(Q2)
Q1.to_csv('Q1.csv')
Q2.to_csv('Q2.csv')