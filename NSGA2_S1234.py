import numpy as np
import random
import GMRA_q
import time

def random_partition(n, k):
    num_list = []
    for i in range(k):
        if n - sum(num_list) > 0 and i < k - 1:
            num = random.randint(0, n - sum(num_list))
            num_list.append(num)
        elif n - sum(num_list) > 0 and i == k - 1:
            num_list.append(n - sum(num_list))
        else:
            num_list.append(0)
    random.shuffle(num_list)
    return num_list


class NSGA2:
    def __init__(self, Q1, Q2, L, La, t, q, P, cycle_time, parallel_subtasks, sequential_subtasks, selective_subtasks, loop_subtasks, pop_size=50, generations=100):
        self.Q1 = Q1
        self.Q2 = Q2
        self.L = L
        self.La = La
        self.t = t
        self.q = q
        self.P = P
        self.c = cycle_time
        self.m, self.n = Q1.shape
        self.J1 = parallel_subtasks
        self.J2 = sequential_subtasks
        self.J3 = selective_subtasks
        self.J4 = loop_subtasks
        self.pop_size = pop_size
        self.generations = generations


    # 计算任务总完成时间
    def calculate_total_time(self, T):
        total_time = 0

        # 计算并行子任务中的一个任务路径的时间
        if self.J1:
            parallel_time = np.max(np.sum(self.Q2[:, self.J1] * T[:, self.J1], axis=0))
            total_time += parallel_time

        # 串行结构：累加串行子任务的完成时间
        if self.J2:
            sequential_time = np.sum(np.sum(self.Q2[:, self.J2] * T[:, self.J2], axis=0))
            total_time += sequential_time

        # 选择结构：子任务的平均时间
        if self.J3:
            selective_time = np.sum(np.sum(self.Q2[:, self.J3] * T[:, self.J3], axis=0) * self.P)
            total_time += selective_time

        # 循环结构：累加乘以循环时间
        if self.J4:
            loop_time = np.sum(self.Q2[:, self.J4] * T[:, self.J4]) * self.c  # 乘以循环时间
            total_time += loop_time

        return total_time

    def calculate_qualification(self,T):
        J124 = self.J1 + self.J2 + self.J4
        qual = 0
        if J124:
            qual += np.sum(self.Q1[:, J124] * T[:, J124]) / len(J124)
        if self.J3:
            qual += np.sum(np.sum(self.Q1[:, self.J3] * T[:, self.J3], axis=0) * self.P)
        return qual


    def evaluate(self, individual):
        """
        Evaluate objective functions and constraints violations.
        """

        f1 = self.calculate_qualification(individual)
        f2 = -self.calculate_total_time(individual)

        return [f1, f2]

    def La_check(self, individual):
        """
        对于已经满足L但是不满足La的个体进行修正
        """
        j_index = list(range(self.n))
        random.shuffle(j_index)
        extra = 0
        for i in range(self.m):
            if np.sum(individual[i, :]) > self.La[i]:
                extra += np.sum(individual[i, :]) - self.La[i]
        for j in j_index:
            index_add = []
            index_drop = []
            add_num = 0
            drop_num = 0
            for i in range(self.m):
                if np.sum(individual[i, :]) < self.La[i]:
                    index_add.append(i)
                    add_num += self.La[i] - np.sum(individual[i, :])
                else:
                    index_drop.append(i)
                    drop_num += individual[i, j]
            reassign_num = min(add_num, drop_num)
            extra = extra - reassign_num
            reassignment_ori = reassign_num
            for i in index_drop:
                num = min(reassign_num, individual[i, j])
                individual[i, j] -= num
                reassign_num -= num
                if reassign_num == 0:
                    break
            diff = reassignment_ori - reassign_num
            for i in index_add:
                num = min(self.La[i] - np.sum(individual[i, :]), diff)
                individual[i, j] += num
                diff -= num
                if diff == 0:
                    break
            if extra <= 0:
                break
        return individual

    def initialize_population(self):
        """
        初始化种群
        """
        pop = []
        for _ in range(self.pop_size):
            individual = np.zeros((self.m, self.n))
            for j in range(self.n):
                individual[:, j] = random_partition(self.L[j], self.m)
            if np.any(np.sum(individual, 1) > self.La):
                self.La_check(individual)
            pop.append(individual)
        return pop

    def non_dominated_sort(self, fitness):
        """
        Perform non-dominated sorting and return the Pareto fronts.
        """
        fronts = [[]]
        S = [[] for _ in range(self.pop_size)]  # 每个个体的支配解
        n = [0 for _ in range(self.pop_size)]  # 每个个体的支配层

        for p in range(self.pop_size):
            for q in range(self.pop_size):
                if self.dominates(fitness[p], fitness[q]):
                    S[p].append(q)
                elif self.dominates(fitness[q], fitness[p]):
                    n[p] += 1
            if n[p] == 0:  # 如果个体p是帕累托解
                fronts[0].append(p)

        i = 0
        while len(fronts[i]) > 0:
            next_front = []
            for p in fronts[i]:
                for q in S[p]:
                    n[q] -= 1
                    if n[q] == 0:
                        next_front.append(q)
            i += 1
            fronts.append(next_front)

        fronts.pop()
        return fronts

    def dominates(self, ind_a, ind_b):
        """
        Return True if ind1 dominates ind2.
        """
        # ind_a 在所有目标上都不劣于 ind_b
        not_worse_in_all = all(a >= b for a, b in zip(ind_a, ind_b))
        # ind_a 在至少一个目标上优于 ind_b
        better_in_at_least_one = any(a > b for a, b in zip(ind_a, ind_b))
        return not_worse_in_all and better_in_at_least_one

    def crowding_distance(self, fronts, fitness):
        """
        Compute crowding distance for each individual in a Pareto front.
        """
        distances = [0] * self.pop_size
        for front in fronts:
            for m in range(len(fitness[0])):
                sorted_front = sorted(front, key=lambda x: fitness[x][m])
                distances[sorted_front[0]] = distances[sorted_front[-1]] = float('inf')
                max_fit = max([fitness[index][m] for index in sorted_front])
                min_fit = min([fitness[index][m] for index in sorted_front])
                for i in range(1, len(front) - 1):
                    distances[sorted_front[i]] += (fitness[sorted_front[i + 1]][m] - fitness[sorted_front[i - 1]][m]) / (max_fit - min_fit)
        return distances

    def selection(self, pop, fronts, distances):
        """
        Perform selection using non-dominated sorting and crowding distance.
        """
        new_pop = []
        i = 0
        while len(new_pop) < self.pop_size:
            front = fronts[i]
            if len(new_pop) + len(front) > self.pop_size:
                sorted_front = sorted(front, key=lambda x: distances[x], reverse=True)
                new_pop.extend(sorted_front[:self.pop_size - len(new_pop)])
            else:
                new_pop.extend(front)
            i += 1
        return [pop[i] for i in new_pop]

    def L_check(self, individual):
        for i in range(self.m):
            for j in range(self.n):
                if np.sum(individual[:, j]) < self.L[j]:
                    individual[i, j] = max(0, individual[i, j] + (self.L[j] - np.sum(individual[:, j])))
                if np.sum(individual[:, j]) > self.L[j]:
                    individual[i, j] = max(0, individual[i, j] - (np.sum(individual[:, j]) - self.L[j]))
        return individual

    def crossover(self, parent1, parent2):
        """
        Perform one-point crossover between two parents.
        """
        parent1 = parent1.reshape(-1)
        parent2 = parent2.reshape(-1)
        point = random.randint(1, len(parent1) - 1)
        child1 = np.concatenate([parent1[:point], parent2[point:]]).reshape(self.m,self.n)
        child2 = np.concatenate([parent2[:point], parent1[point:]]).reshape(self.m,self.n)
        for child in child1,child2:
            if np.any(np.sum(child, axis=0) != self.L):
                child = self.L_check(child)
            if np.any(np.sum(child,axis=1) > self.La):
                child = self.La_check(child)
        return child1, child2

    def mutate(self, individual, mutation_rate=0.01):
        """
        变异操作
        """
        new_indi = individual.copy()
        if random.random() < mutation_rate:
            j = random.randint(0, self.n-1)
            i1,i2 = random.sample(range(self.m),2)
            new_indi[i1, j] = individual[i2, j]
            new_indi[i2, j] = individual[i1, j]
            if np.any(np.sum(new_indi, axis=1) > self.La):
                new_indi = self.La_check(new_indi)
        return new_indi

    def run(self):
        """
        Main loop for NSGA-II.
        """
        time1 = time.time()
        pop = self.initialize_population()
        for gen in range(self.generations):
            fitness = []
            for indi in pop:
                f = self.evaluate(indi)
                fitness.append(f)
            fronts = self.non_dominated_sort(fitness)
            distances = self.crowding_distance(fronts, fitness)

            # Selection and reproduction
            new_pop = self.selection(pop, fronts, distances)
            offspring = []
            while len(offspring) < self.pop_size:
                parent1, parent2 = random.sample(new_pop, 2)
                child1, child2 = self.crossover(parent1, parent2)
                offspring.append(self.mutate(child1))
                offspring.append(self.mutate(child2))
            pop = offspring[:self.pop_size]

        # Final evaluation
        fitness = []
        for individual in pop:
            f= self.evaluate(individual)
            f[1] = -f[1]
            if f[1] <= self.t:
                fitness.append(f)
        optimal_fit = max(fitness, key=lambda x: x[0])
        time2 = time.time()
        SolutionTime = int(round((time2-time1) * 1000))
        return pop, optimal_fit[0],SolutionTime

if __name__ == '__main__':
    # 测试代码可以在这里运行
    M = 2  # 目标函数个数
    L = [10] * 30
    La = [10, 20, 15, 10, 15, 10, 20, 20, 15, 30,
          15, 10, 15, 10, 25, 20, 30, 10, 20, 10,
          15, 20, 15, 25, 10, 10, 10, 25, 10, 20]
    L = L
    La = La
    Q1 = np.load('Q1.npy')  # 资质矩阵
    Q2 = np.load('Q2.npy')  # 时间矩阵
    q = 0.5  # 资质阈值
    #GMRA_T,_,_ = GMRA_q.GMRA(Q1,L,La,q).GMRA_solve()
    t = 2700  # 时间阈值
    P = [0.3, 0.3, 0.4]  # 选择结构任务的选择概率
    cycle_time = 2  # 循环结构的循环时间
    parallel_subtasks = [2, 3, 4]
    selective_subtasks = [6, 7, 8]
    loop_subtasks = [10, 11, 12, 13]
    sequential_subtasks = list(range(30))
    S = parallel_subtasks + selective_subtasks + loop_subtasks
    for s in S:
        sequential_subtasks.remove(s)
    m = Q1.shape[0]
    n = Q1.shape[1]
    nagent = Q1.shape[0]
    nrole = Q1.shape[1]
    problem = NSGA2(Q1, Q2, L, La, t, q, P, cycle_time, parallel_subtasks, sequential_subtasks, selective_subtasks, loop_subtasks)
    pop,ObjV,SolutionTime = problem.run()
    #print(pop)
    print(f'目标函数：{ObjV}')
    print(f'运行时间：{SolutionTime}ms')

