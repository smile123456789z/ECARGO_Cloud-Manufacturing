# ================ 详细中文说明（2026-11-20，仅注释） ================
# 文件：ECARGO/Greedy_S1234.py
# 职责：按质量/单位耗时排序的四结构贪心构造算法。
# 输入：与通用 S1234 相同的十二项模型参数。
# 输出：solve 返回 (T,质量,毫秒)；完成时间可另调用 calculate_total_time。
# 求解器：搜索不调用求解器；新随机输入的基准 t 在实验层另行求解。
# 随机与场景：给定输入时流程确定；直接入口仍是原 30×30 四结构演示，不是图 8。
# 说明：本轮只更正/增加#注释；完整目录、接口和运行命令见项目文件完整说明.md。
# 文件用途：以质量/耗时比为排序依据，快速构造包含 S1/S2/S3/S4 四种结构的资源分配。
# S1=并行，S2=串行，S3=概率选择，S4=循环；索引均从 0 开始。
# solve 保留三项返回接口；若原搜索流程未满足全部需求，明确报 SearchFailure。
import numpy as np
import time

from ECARGO.runtime import DATA_DIR, allocation_issues, validate_inputs, SearchFailure

# 类 Greedy：保存此文件的模型数据及方法。
class Greedy:
    # 用途：保存输入及四种任务集合，并预计算用于贪心排序的 Q1/Q2。
    # --- Greedy.__init__ ---
    # 保存构造参数并建立本对象需要的状态；构造本身不等于完成一次求解。
    # 参数 Q1：m×n 单位质量/资质矩阵。
    # 参数 Q2：m×n 单位资源耗时矩阵，要求正且有限。
    # 参数 L：n 项整数任务需求，约束 T 的列和。
    # 参数 La：m 项整数服务容量，限制 T 的行和。
    # 参数 t：任务完成时间上限，单位与时间矩阵相同。
    # 参数 q：最低质量门槛；现有模型允许 Q=q。
    # 参数 P：与选择任务列表顺序对应的概率向量。
    # 参数 cycle_time：循环执行次数，正整数。
    # 参数 parallel_subtasks：并行任务的 0-based 列索引。
    # 参数 sequential_subtasks：串行任务的 0-based 列索引。
    # 参数 selective_subtasks：选择任务的 0-based 列索引，顺序对应 P。
    # 参数 loop_subtasks：循环任务的 0-based 列索引。
    # 返回/副作用：不返回计算解；状态保存在对象属性。
    def __init__(self, Q1, Q2, L, La, t, q, P, cycle_time, parallel_subtasks, sequential_subtasks, selective_subtasks, loop_subtasks):
        validate_inputs(Q1, L, La, q, Q2=Q2, t=t, P=P,
                        structures=[parallel_subtasks, sequential_subtasks, selective_subtasks, loop_subtasks])
        # 排序分数是单位耗时获得的质量；上方 validate_inputs 已拒绝非正/非有限 Q2。
        # 排序指标为质量/单位耗时；构造前公共校验已要求 Q2 全部为正。
        self.Q = Q1 / Q2
        self.Q1 = Q1
        self.Q2 = Q2
        self.L = L
        self.La = La
        self.t = t
        self.q = q
        self.m, self.n = Q1.shape
        self.S1 = parallel_subtasks
        self.S2 = sequential_subtasks
        self.S3 = selective_subtasks
        self.S4 = loop_subtasks
        self.c = cycle_time
        self.P = P # 选择结构的任务选择概率

    # 计算任务总完成时间
    # 用途：按并行取最长、串行求和、选择按概率加权、循环乘次数的模型计算完成时间。
    # --- Greedy.calculate_total_time ---
    # 按并行最长、串行累加、选择概率及循环次数计算资源加权任务完成时间。
    # 参数 T：m×n 资源分配矩阵，元素表示原子工作量数量。
    # 返回/副作用：float 任务完成时间标量。
    def calculate_total_time(self, T):
        total_time = 0

        # 计算并行子任务中的一个任务路径的时间
        if self.S1:
            parallel_time = np.max(np.sum(self.Q2[:, self.S1] * T[:, self.S1],axis=0))
            total_time += parallel_time

        # 串行结构：累加串行子任务的完成时间
        if self.S2:
            sequential_time = np.sum(np.sum(self.Q2[:, self.S2] * T[:, self.S2], axis=0))
            total_time += sequential_time

        # 选择结构：子任务的平均时间
        if self.S3:
            selective_time = np.sum(np.sum(self.Q2[:, self.S3] * T[:, self.S3], axis=0)*self.P)
            total_time += selective_time

        # 循环结构：累加乘以循环时间
        if self.S4:
            loop_time = np.sum(self.Q2[:, self.S4] * T[:, self.S4]) * self.c  # 乘以循环时间
            total_time += loop_time

        return total_time

    # 用途：计算每个服务/任务还能分配的最大资源量，取剩余任务需求与服务容量的较小值。
    # --- Greedy.calculate_remain ---
    # 依据剩余任务需求、剩余服务容量和资质门槛计算每格可分配量。
    # 参数 T：m×n 资源分配矩阵，元素表示原子工作量数量。
    # 返回/副作用：m×n 非负剩余可分配矩阵。
    def calculate_remain(self, T):
        T_remain = np.zeros([self.m, self.n])
        L_remain = self.L - np.sum(T, 0)
        La_remain = self.La - np.sum(T, 1)
        for i in range(self.m):
            for j in range(self.n):
                # 与原数学模型一致：低于 q 禁止，等于 q 可以分配。
                # 严格低于门槛才禁止；等于 q 仍可分配，与现有整数规划一致。
                if self.Q1[i, j] < self.q:
                    T_remain[i, j] = 0
                else:
                    T_remain[i, j] = min(L_remain[j], La_remain[i])

        return T_remain

    # 用途：尝试在当前任务无剩余可分配资源时换用更快的服务；solve 中的调用目前被注释掉。
    # --- Greedy.check ---
    # 原 Greedy 的备用换服务修复方法；solve 的调用被注释，实际搜索不使用它。
    # 参数 T_remain：当前每个服务/任务还能分配的资源上限。
    # 参数 T：m×n 资源分配矩阵，元素表示原子工作量数量。
    # 参数 j：当前任务列索引。
    # 返回/副作用：调整后的分配矩阵。
    def check(self, T_remain, T, j):
        i = 0
        while np.sum(T[:, j]) < self.L[j] and np.sum(T_remain[:, j]) == 0:
            if T[i, j] != 0:
                index = np.where(self.Q2[:, j] < self.Q2[i, j])[0]
                i1 = index[np.argmax(self.Q1[index,j])]
                x = (self.L[j] - np.sum(T[:, j])) / (self.Q2[i, j] / self.Q2[i1, j] - 1)
                x = np.ceil(x)
                T[i, j] -= x
                T[i1, j] += self.L[j] - np.sum(T[:, j])
            i += 1
        return T

    # 用途：非选择任务总质量除以其任务数，再加上选择分支的概率加权质量，与综合模型保持同一指标。
    # --- Greedy.calculate_qualification ---
    # 返回非选择任务平均累计质量加选择期望质量，与原综合目标同义。
    # 参数 T：m×n 资源分配矩阵，元素表示原子工作量数量。
    # 返回/副作用：float 质量目标。
    def calculate_qualification(self,T):
        S = self.S1 + self.S2 + self.S4
        qual = 0
        if S:
            qual += np.sum(self.Q1[:,S] * T[:,S])/len(S)
        if self.S3:
            qual += np.sum(np.sum(self.Q1[:,self.S3] * T[:,self.S3], axis=0) * self.P)
        return qual


    # 用途：逐任务按质量/耗时比降序分配资源，超出总时间上限时撤销本次分配并继续尝试。
    # --- Greedy.solve ---
    # 完成本文件规定的求解/构造过程；读取其返回接口和状态后再统计。
    # 返回/副作用：本函数职责中说明的结果或对象状态。
    def solve(self):
        time1 = time.time()
        # 记录指派结果
        T = np.zeros([self.m, self.n])
        # 不断更新解直到将任务全部分配完成
        for j in range(self.n):
            # 为任务 j 选择资格值最高的服务，按照资格值排序
            # 按质量/耗时比排序；下面一次尽量填满剩余需求或服务容量，并非逐单位分配。
            # 按固定任务顺序处理，各列优先使用单位时间质量较高的服务。
            service_indices = np.argsort(-self.Q[:, j])
            for i in service_indices:
                T_remain = self.calculate_remain(T)
                if T_remain[i,j] <= 0:
                    continue  # 对下一个服务进行分配
                else:
                    # 一次尽量分配剩余需求和容量的最小值；不是逐原子单位局部搜索。
                    T[i, j] += T_remain[i, j]
                # 检查时间约束
                completion_time = self.calculate_total_time(T)
                if completion_time > self.t:
                    # 超过 t 时将该格清零，再尝试后续服务；不会搜索该格的较小可行分配量。
                    # 沿原规则撤销该格整次分配，没有搜索同一格较小的可行数量。
                    T[i, j] = 0  # 回滚该任务分配
                    continue
        # 结果
        average_qualification = self.calculate_qualification(T)
        completion_time = self.calculate_total_time(T)
        time2 = time.time()
        solution_time = int(round((time2-time1) * 1000))
        # 保存最终候选，即使校验失败也可输出 failed_T 供排查。
        self.assignment = T.copy()
        issues = allocation_issues(T, self.Q1, self.L, self.La, self.q, completion_time, self.t)
        if issues:
            raise SearchFailure("Greedy 沿用原搜索流程但未得到可行解：" + "；".join(issues))
        return T, average_qualification, solution_time


# 示例
# 入口保留原 30×30 混合演示（不是论文图 7/图 8），从 GMRATC 目录读取数据。
# 直接运行入口：仅在作为脚本执行时触发；被其他模块导入不会自动跑实验。
# 入口行为：与通用 S1234 相同的十二项模型参数。；solve 返回 (T,质量,毫秒)；完成时间可另调用 calculate_total_time。
def main():
    L = [10] * 30
    La = [10, 20, 15, 10, 15, 10, 20, 20, 15, 30,
          15, 10, 15, 10, 25, 20, 30, 10, 20, 10,
          15, 20, 15, 25, 10, 10, 10, 25, 10, 20]
    Q1 = np.load(DATA_DIR / 'Q1.npy')
    Q2 = np.load(DATA_DIR / 'Q2.npy')
    parallel_subtasks = [2,3,4]
    selective_subtasks = [6,7,8]
    loop_subtasks = [10, 11, 12, 13]
    sequential_subtasks = list(range(30))
    S = parallel_subtasks+selective_subtasks+loop_subtasks
    for s in S:
        sequential_subtasks.remove(s)
    t = 2000  # 时间阈值
    q = 0.5  # 资质阈值
    P = [0.3,0.3,0.4]  # 选择结构任务的选择概率
    cycle_time = 2  # 循环结构的循环时间
    problem = Greedy(Q1, Q2, L, La, t, q, P, cycle_time, parallel_subtasks,sequential_subtasks,selective_subtasks,loop_subtasks)
    assignment, avg_qualification, SolutionTime = problem.solve()
    print("指派结果：", assignment)
    print("平均资质：", avg_qualification)
    print("计算时间：", SolutionTime,'ms')
    print(np.sum(assignment,axis=0))
    print(np.sum(assignment,axis=1))


if __name__ == "__main__":
    main()
