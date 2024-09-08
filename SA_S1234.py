import numpy as np

# 假设有 m 个云服务（CS），n 个子任务，每个子任务属于不同的任务模式
m = 5  # 云服务数量
n = 4  # 子任务数量

# 随机生成资格矩阵 Q (m x n)，表示每个服务对每个任务的资格值（0到1之间）
Q = np.random.rand(m, n)

# 随机生成时间矩阵 Time (m x n)，表示每个服务完成某个任务所需时间
Time = np.random.randint(1, 10, (m, n))

# 角色能力限制（每个CS可以完成的最大工作量）
ability_limits = np.random.randint(5, 15, m)

# 任务工作量需求（每个任务需要的最小工作量）
task_requirements = np.random.randint(5, 10, n)

# 时间约束 t (任务的总耗费时间不能超过 t)
t_max = 50  # 时间上限

# 定义不同模式的任务集合
parallel_tasks = [0, 1]  # 并行结构的子任务集合
sequential_tasks = [2]  # 串行结构的子任务集合
loop_tasks = [3]  # 循环结构的子任务集合


# 定义资格值目标函数（总资格值）
def objective_function(T):
    total_qualification = np.sum(Q * T)
    return total_qualification


# 计算时间约束函数，计算不同模式下的总时间
def calculate_total_time(T):
    total_time = 0

    # 并行结构：取并行子任务中最大完成时间
    if parallel_tasks:
        parallel_time = np.max(np.sum(Time[:, parallel_tasks] * T[:, parallel_tasks], axis=0))
        total_time += parallel_time

    # 串行结构：累加串行子任务的完成时间
    if sequential_tasks:
        sequential_time = np.sum(np.sum(Time[:, sequential_tasks] * T[:, sequential_tasks], axis=0))
        total_time += sequential_time

    # 循环结构：假设循环执行n次
    if loop_tasks:
        loop_time = np.sum(np.sum(Time[:, loop_tasks] * T[:, loop_tasks], axis=0)) * 2  # 假设循环两次
        total_time += loop_time

    return total_time


# 定义可行性检查函数（确保能力限制、任务需求满足且时间不超过上限）
def is_feasible(T):
    # 检查每个任务是否满足需求
    task_fulfillment = np.sum(T, axis=0)
    if np.any(task_fulfillment < task_requirements):
        return False

    # 检查每个服务是否超出能力限制
    service_load = np.sum(T, axis=1)
    if np.any(service_load > ability_limits):
        return False

    # 检查时间约束
    total_time = calculate_total_time(T)
    if total_time > t_max:
        return False

    return True


# 随机生成初始解 T (m x n)，并确保它满足约束
def generate_initial_solution():
    T = np.zeros((m, n))
    for j in range(n):
        for i in range(m):
            # 随机分配任务，确保初始解满足约束
            if np.random.rand() > 0.5:
                T[i, j] = min(task_requirements[j] - np.sum(T[:, j]), ability_limits[i])
        if np.sum(T[:, j]) < task_requirements[j]:  # 如果某任务没有足够工作量
            T[np.argmax(ability_limits), j] = task_requirements[j] - np.sum(T[:, j])
    return T


# 生成解的邻域（通过随机修改当前解）
def perturb_solution(T):
    new_T = T.copy()
    # 随机选择一个服务和一个任务，调整分配量
    i = np.random.randint(0, m)
    j = np.random.randint(0, n)
    # 随机调整分配的工作量
    if new_T[i, j] > 0:
        new_T[i, j] -= 1
    else:
        new_T[i, j] += 1
    return new_T


# 模拟退火算法
def simulated_annealing(T_init, T_min, alpha, max_iter):
    current_solution = T_init
    current_cost = objective_function(current_solution)
    T = 1000  # 初始温度
    iteration = 0

    while T > T_min and iteration < max_iter:
        # 生成新解
        new_solution = perturb_solution(current_solution)

        # 检查新解的可行性
        if not is_feasible(new_solution):
            continue

        new_cost = objective_function(new_solution)

        # 判断是否接受新解
        if new_cost > current_cost or np.random.rand() < np.exp((new_cost - current_cost) / T):
            current_solution = new_solution
            current_cost = new_cost

        # 降温
        T *= alpha
        iteration += 1

    return current_solution, current_cost


# 运行模拟退火算法
initial_solution = generate_initial_solution()
final_solution, final_cost = simulated_annealing(initial_solution, T_min=1e-3, alpha=0.95, max_iter=1000)

print("初始解：")
print(initial_solution)
print("最终解：")
print(final_solution)
print(f"最终资格值：{final_cost}")
