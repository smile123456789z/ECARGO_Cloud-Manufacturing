import random
import numpy as np
import copy
import time

'''用GA解决GMRA问题'''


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


class GMRA:
    def __init__(self, Q, P, L, La, p, t, num_individuals, num_generations, mutation_rate, cross_rate):
        self.Q = Q
        self.P = P
        self.L = L
        self.La = La
        self.p = p
        self.t = t
        self.m = Q.shape[0]
        self.n = Q.shape[1]
        self.mn = self.m * self.n
        self.NIND = num_individuals
        self.maxgen = num_generations
        self.a = mutation_rate
        self.b = cross_rate

    def La_check(self, individual):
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

    def t_check(self, individual):
        extra = np.sum(np.sum(individual * self.P, 0)*self.p) - self.t
        avg_p = np.sum(individual * self.P, 0)/np.sum(individual,0)
        j_index = list(range(self.n))
        random.shuffle(j_index)
        for j in j_index:
            index_add = []
            index_drop = []
            add_num = 0
            drop_num = 0
            for i in range(self.m):
                if self.P[i, j] < avg_p[j]:
                    index_add.append(i)
                    add_num += self.La[i] - np.sum(individual[i, :])
                else:
                    index_drop.append(i)
                    drop_num += individual[i, j]
            reassign_num = min(add_num, drop_num)
            reassignment_ori = reassign_num
            for i in index_drop:
                num = min(reassign_num, individual[i, j])
                individual[i, j] -= num
                reassign_num -= num
                extra -= num * self.P[i, j] * self.p[j]
                if reassign_num == 0:
                    break
            diff = reassignment_ori - reassign_num
            for i in index_add:
                num = min(self.La[i] - np.sum(individual[i, :]), diff)
                individual[i, j] += num
                diff -= num
                extra += num * self.P[i, j] * self.p[j]
                if diff == 0:
                    break
            if extra <= 0:
                break
        return individual

    # 创建初始种群
    def create_population(self):
        population = []
        for _ in range(self.NIND):
            individual = np.zeros((self.m, self.n))
            for j in range(self.n):
                individual[:, j] = random_partition(self.L[j], self.m)
            if np.any(np.sum(individual, 1) > self.La):
                self.La_check(individual)
            if np.sum(np.sum(individual * self.P, 0)*self.p) > self.t:
                self.t_check(individual)
            population.append(individual)
        return population

    # 计算适应度
    def calculate_fitness(self, individual):
        fitness = np.sum(np.sum(self.Q * individual, 0) * self.p)
        if np.sum(np.sum(self.P * individual, axis=0) * self.p) > self.t or np.any(np.sum(individual,0)!=self.L) or np.any(np.sum(individual,1)>self.La):
            fitness = 0
        return fitness

    # 选择
    def selection(self, population):
        selected = []
        for _ in range(len(population)):
            individual1 = random.choice(population)
            individual2 = random.choice(population)
            if self.calculate_fitness(individual1) > self.calculate_fitness(individual2):
                selected.append(individual1)
            else:
                selected.append(individual2)
        return selected

    # 交叉
    def crossover(self, parent1, parent2):
        child1 = copy.deepcopy(parent1)
        child2 = copy.deepcopy(parent2)
        if random.random() < self.b:
            column = random.randint(0, self.n - 1)
            child1[:, column] = parent2[:, column]
            child2[:, column] = parent1[:, column]
            for child in child1, child2:
                if np.any(np.sum(child, 1) > self.La):
                    self.La_check(child)
                if np.sum(np.sum(child * self.P, 0)*self.p) > self.t:
                    self.t_check(child)
        return child1, child2

    # 变异
    def mutation(self, individual):
        if random.random() < self.a:
            index1, index2 = random.sample(range(self.m), 2)
            len1 = individual[index1, :].copy()
            len2 = individual[index2, :].copy()
            individual[index1, :], individual[index2, :] = len2, len1
            if np.any(np.sum(individual, 1) > self.La):
                self.La_check(individual)
            if np.sum(np.sum(individual * self.P, 0)*self.p) > self.t:
                self.t_check(individual)
        return individual

    # 主程序
    def genetic_algorithm(self):
        best_individual = []
        best_fitness = []
        t1 = int(round(time.time() * 1000))
        population = self.create_population()
        for generation in range(self.maxgen):
            population = sorted(population, reverse=True, key=lambda x: self.calculate_fitness(x))
            selected = self.selection(population)
            next_population = []
            while len(next_population) < self.NIND:
                parent1, parent2 = random.sample(selected, 2)
                child1, child2 = self.crossover(parent1, parent2)
                next_population.append(self.mutation(child1))
                next_population.append(self.mutation(child2))
            best_individual.append(max(population, key=lambda x: self.calculate_fitness(x)))
            best_fitness.append(self.calculate_fitness(best_individual[-1]))
            population = next_population
        best_solution = best_individual[np.argmax(best_fitness)]
        best_result = np.max(best_fitness)
        t2 = int(round(time.time() * 1000))
        Solution_time = t2 - t1
        return best_solution, best_result, Solution_time


# 测试
if __name__ == '__main__':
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
    p = [0.25, 0.2, 0.1, 0.15, 0.3]
    t = 8200  # 时间阈值
    q = 0.5  # 资质阈值
    m = Q1.shape[0]
    n = Q1.shape[1]
    num_individuals = 100  # 种群中个体数量
    num_generations = 500  # 迭代次数
    mutation_rate = 0.2  # 变异率
    cross_rate = 0.7  # 交叉率
    GMRA = GMRA(Q1, Q2, L, La, p, t, num_individuals, num_generations, mutation_rate, cross_rate)
    best_solution, best_result, solution_time = GMRA.genetic_algorithm()
    print("最优解:", best_solution)
    print(np.sum(best_solution, 0))
    print(np.sum(best_solution, 1))
    print("Average GMRA:", best_result)
    print("Completion_time =", np.sum(np.sum(Q2 * best_solution, axis=0) * p))
    print("计算时间：", solution_time, "ms")
