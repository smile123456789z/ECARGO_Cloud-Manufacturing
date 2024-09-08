import random
import numpy as np
import copy
import time


class NSGA_GMRA:
    def __init__(self, Q, L, La, num_individuals, num_generations, mutation_rate, cross_rate):
        self.Q = Q
        self.L = L
        self.La = La
        self.m = Q.shape[0]
        self.n = Q.shape[1]
        self.mn = self.m * self.n
        self.NIND = num_individuals
        self.maxgen = num_generations
        self.a = mutation_rate
        self.b = cross_rate

    # 处理约束，使染色体保持在可行域内
    def constraint(self, individual):
        flag = 0
        while flag == 0:
            for i in range(self.m):
                for j in range(self.n):
                    if np.sum(individual[:, j]) < self.L[j]:
                        individual[i, j] = min(self.La[i], individual[i, j] + (self.L[j] - np.sum(individual[:, j])))
                    if np.sum(individual[:, j]) > self.L[j]:
                        individual[i, j] = max(0, individual[i, j] - (np.sum(individual[:, j]) - self.L[j]))
                    if np.sum(individual[i, :]) > self.La[i]:
                        individual[i, j] = max(0, individual[i, j] - (np.sum(individual[i, :]) - self.La[i]))
            if np.all(np.sum(individual, 0) == np.array(self.L)) and np.all(np.sum(individual, 1) <= np.array(self.La)):
                flag = 1
        return individual

    # 创建初始种群
    def create_population(self):
        population = []
        individual = np.ones((self.m, self.n))*random.randint(0, max(self.L + self.La))
        for _ in range(self.NIND):
            population.append(self.constraint(individual))
        return population

    # 计算适应度
    def calculate_fitness(self, individual):
        fitness = np.sum(self.Q * individual)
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
            if random.random() < 0.5:
                point = random.randint(0, self.n-1)
                child1[:, point] = parent2[:, point]
                child2[:, point] = parent1[:, point]
            else:
                point = random.randint(0, self.m - 1)
                child1[point, :] = parent2[point, :]
                child2[point, :] = parent1[point, :]
        child1 = self.constraint(child1)
        child2 = self.constraint(child2)
        return child1, child2

    # 变异
    def mutation(self, individual):
        if random.random() < self.a:
            point1, point2 = random.sample(range(self.mn), 2)
            individual[int(point1/self.n), point1 % self.n] = individual[int(point2/self.n), point2 % self.n]
            individual[int(point2 / self.n), point2 % self.n] = individual[int(point1/self.n), point1 % self.n]
            for index in point1, point2:
                i = int(index/self.n)
                j = index % self.n
                if np.sum(individual[:, j]) < self.L[j]:
                    individual[i, j] = min(self.La[i], individual[i, j] + (self.L[j] - np.sum(individual[:, j])))
                if np.sum(individual[:, j]) > self.L[j]:
                    individual[i, j] = max(0, individual[i, j] - (np.sum(individual[:, j]) - self.L[j]))
                if np.sum(individual[i, :]) > self.La[i]:
                    individual[i, j] = max(0, individual[i, j] - (np.sum(individual[i, :]) - self.La[i]))
        return individual

    # 主程序
    def genetic_algorithm(self):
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
            population = next_population
        best_individual = max(population, key=lambda x: self.calculate_fitness(x))
        best_fitness = self.calculate_fitness(best_individual)
        t2 = int(round(time.time() * 1000))
        SolutionTime = t2 - t1
        return best_individual, best_fitness, SolutionTime


# 测试
if __name__ == '__main__':
    L = [1500, 500, 1000, 2000, 500]
    La = [1050, 1000, 1250, 1000, 500, 1000, 500, 750, 800]
    Q = np.array([
        [0.55, 0.97, 0.69, 0.43, 0.65],
        [0.40, 0.71, 0.60, 0.74, 0.91],
        [0.71, 0.80, 0.66, 0.57, 0.69],
        [0.59, 0.40, 0.87, 0.97, 0.74],
        [0.91, 0.70, 0.73, 0.48, 0.60],
        [0.50, 0.71, 0.83, 0.74, 0.71],
        [0.71, 0.80, 0.56, 0.57, 0.69],
        [0.40, 0.71, 0.60, 0.64, 0.91],
        [0.68, 0.70, 0.66, 0.57, 0.76],
    ])  # 资质矩阵
    num_individuals = 100  # 种群中个体数量
    num_generations = 500  # 迭代次数
    mutation_rate = 0.2  # 变异率
    cross_rate = 0.7  # 交叉率
    GMRA = NSGA_GMRA(Q, L, La, num_individuals, num_generations, mutation_rate, cross_rate)
    best_solution, best_cost, solution_time = GMRA.genetic_algorithm()
    print("最优解:", best_solution)
    print("最优解成本:", best_cost)
    print("计算时间", solution_time, "ms")
