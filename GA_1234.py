import numpy as np

# 遗传算法的参数设置
population_size = 50  # 种群规模
generations = 100  # 进化代数
mutation_rate = 0.1  # 变异概率
crossover_rate = 0.8  # 交叉概率

# 问题定义
m = 5  # 云服务数量
n = 5  # 子任务数量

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
selective_tasks = [4]  # 选择结构的子任务集合

# 选择结构子任务的发生概率 (假设这些概率已知并给定)
selective_probabilities = np.random.rand(len(selective_tasks))


# 计算不同模式下的总时间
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

    # 循环结构：假设循环执行2次
    if loop_tasks:
        loop_time = np.sum(np.sum(Time[:, loop_tasks] * T[:, loop_tasks], axis=0)) * 2  # 假设循环两次
        total_time += loop_time

    # 选择结构：根据子任务的发生概率加权计算时间
    if selective_tasks:
        selective_time = np.sum(
            selective_probabilities * np.sum(Time[:, selective_tasks] * T[:, selective_tasks], axis=0))
        total_time += selective_time

    return total_time


# 适应度函数：最大化资格值，并惩罚违反时间和能力约束的解
def fitness_function(T):
    # 计算资格值
    total_qualification = np.sum(Q * T)

    # 计算总时间
    total_time = calculate_total_time(T)

    # 检查时间约束是否被违反
    time_penalty = max(0, total_time - t_max) * 10  # 违反时间约束时的惩罚

    # 检查能力约束是否被违反
    service_load = np.sum(T, axis=1)
    ability_penalty = np.sum(np.maximum(0, service_load - ability_limits)) * 10  # 违反能力约束时的惩罚

    # 总适应度 = 资格值 - 违约惩罚
    return total_qualification - time_penalty - ability_penalty


# 初始化种群：随机生成初始任务分配方案
def initialize_population():
    population = []
    for _ in range(population_size):
        T = np.zeros((m, n))
        for j in range(n):
            remaining_task = task_requirements[j]
            while remaining_task > 0:
                i = np.random.randint(m)
                assignable_work = min(remaining_task, ability_limits[i])
                T[i, j] = assignable_work
                remaining_task -= assignable_work
        population.append(T)
    return population


# 选择操作：轮盘赌选择
def selection(population, fitness_scores):
    total_fitness = np.sum(fitness_scores)

    if total_fitness == 0:  # 防止总适应度为0的情况
        return population[np.random.randint(len(population))]  # 随机选择一个染色体

    pick = np.random.rand() * total_fitness
    current = 0
    for i, T in enumerate(population):
        current += fitness_scores[i]
        if current > pick:
            return T.copy()

    return population[np.random.randint(len(population))]  # 作为默认选择，防止返回 None


# 交叉操作：单点交叉
def crossover(parent1, parent2):
    if parent1 is None or parent2 is None:  # 检查输入是否有效
        return parent1.copy(), parent2.copy()

    if np.random.rand() < crossover_rate:
        point = np.random.randint(1, n)  # 在任务维度上选择交叉点
        child1 = np.hstack((parent1[:, :point], parent2[:, point:]))
        child2 = np.hstack((parent2[:, :point], parent1[:, point:]))
        return child1, child2
    return parent1.copy(), parent2.copy()


# 变异操作：随机调整任务分配
def mutation(T):
    if np.random.rand() < mutation_rate:
        i = np.random.randint(m)
        j = np.random.randint(n)
        T[i, j] = np.random.randint(0, task_requirements[j] + 1)  # 随机改变某个任务的分配
    return T


# 遗传算法主程序
def genetic_algorithm():
    population = initialize_population()

    for gen in range(generations):
        # 计算适应度
        fitness_scores = np.array([fitness_function(T) for T in population])

        # 记录当前代的最优解
        best_idx = np.argmax(fitness_scores)
        best_solution = population[best_idx]
        best_fitness = fitness_scores[best_idx]

        # 打印每代的最优解
        print(f"Generation {gen + 1}, Best Fitness: {best_fitness}")

        # 新一代的种群
        new_population = []

        # 选择、交叉、变异生成新种群
        while len(new_population) < population_size:
            parent1 = selection(population, fitness_scores)
            parent2 = selection(population, fitness_scores)

            # 防止父代为 None
            if parent1 is None or parent2 is None:
                continue

            child1, child2 = crossover(parent1, parent2)
            new_population.append(mutation(child1))
            new_population.append(mutation(child2))

        population = new_population[:population_size]  # 保持种群规模不变

    # 返回最优解
    return best_solution, best_fitness


# 运行遗传算法
best_solution, best_fitness = genetic_algorithm()

print("最优任务分配矩阵：")
print(best_solution)
print(f"最优适应度值：{best_fitness}")
