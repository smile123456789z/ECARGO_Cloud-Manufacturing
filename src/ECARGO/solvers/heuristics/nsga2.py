"""SCOS-S1234 的约束 NSGA-II 搜索；数学模型与论文 Algorithm 1 保持一致。

决策量仍为非负整数分配矩阵。质量是论文目标，完成时间用于搜索折中并作为
硬约束；最终返回历史可行解中的最高质量，不把时间加入质量权重。
默认交叉率 0.95、变异率 0.1，与论文参数一致；独立运行默认采用原30×30四结构输入。
"""
from collections import Counter, deque
import random
from time import perf_counter

import numpy as np

from ECARGO.runtime import allocation_issues, validate_inputs, SearchFailure


def random_partition(n, k, rng=None):
    """把整数需求随机拆成 k 份；初始化仅对合格服务调用。"""
    rng = random if rng is None else rng
    if k < 1:
        raise ValueError('拆分份数必须为正。')
    remaining, parts = int(n), []
    for _ in range(k - 1):
        amount = rng.randint(0, remaining)
        parts.append(amount)
        remaining -= amount
    parts.append(remaining)
    rng.shuffle(parts)
    return parts


class NSGA2:
    def __init__(self, Q1, Q2, L, La, t, q, P, cycle_time, parallel_subtasks,
                 sequential_subtasks, selective_subtasks, loop_subtasks,
                 pop_size=50, generations=100, crossover_rate=0.95,
                 mutation_rate=0.1, *, seed=None):
        validate_inputs(Q1, L, La, q, Q2=Q2, t=t, P=P,
                        structures=[parallel_subtasks, sequential_subtasks,
                                    selective_subtasks, loop_subtasks])
        if t is None:
            raise ValueError('NSGA-II 需要给定原模型的时间上限 t。')
        if cycle_time < 1 or int(cycle_time) != cycle_time:
            raise ValueError('循环次数必须为正整数。')
        if (int(pop_size) != pop_size or pop_size < 2
                or int(generations) != generations or generations < 0
                or not all(np.isfinite(rate) and 0 <= rate <= 1
                           for rate in (crossover_rate, mutation_rate))):
            raise ValueError('种群至少为 2、代数非负且均为整数；交叉/变异率在 [0,1] 内。')
        if seed is not None and (int(seed) != seed or seed < 0):
            raise ValueError('随机种子必须为非负整数。')
        # 复制输入供搜索使用，修复只调整候选 T，不调整 Q/L/La/t/q/P/结构。
        self.Q1, self.Q2 = np.array(Q1, copy=True), np.array(Q2, copy=True)
        self.L, self.La = np.array(L, dtype=int), np.array(La, dtype=int)
        self.t, self.q, self.P, self.c = t, q, np.array(P, copy=True), cycle_time
        self.m, self.n = self.Q1.shape
        self.J1, self.J2 = list(parallel_subtasks), list(sequential_subtasks)
        self.J3, self.J4 = list(selective_subtasks), list(loop_subtasks)
        self.pop_size, self.generations = int(pop_size), int(generations)
        self.crossover_rate, self.mutation_rate = crossover_rate, mutation_rate
        self.eligible = self.Q1 >= self.q
        self.seed = random.SystemRandom().randrange(2**64) if seed is None else int(seed)
        self.rng = random.Random(self.seed)
        self._reset_records()

    def _reset_records(self):
        self.best_solution = self.assignment = None
        self.best_objective = self.best_completion_time = None
        self.feasible_count = self.feasible_evaluations = self.evaluations = 0
        self.history, self.failure_issues = [], []
        self.solution_time_ms = None
        self._closest_key = None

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
        # 将最小化时间转为最大化负时间，从而与质量目标使用相同的支配比较方向。
        # 将时间取负号，让两个适应度都按越大越好比较。
        f2 = -self.calculate_total_time(individual)

        return [f1, f2]

    def _fill_demands(self, T):
        """在合格服务图上补需求；必要时用交替增广路径释放容量。

        增广只处理整数需求/容量匹配，不调用优化求解器、不使用其最优解。
        若资格容量不足，保留需求缺口，供约束排序和明确失败报告使用。
        """
        used = T.sum(axis=1)
        task_order = list(range(self.n))
        self.rng.shuffle(task_order)
        for j in task_order:
            deficit = int(self.L[j] - T[:, j].sum())
            while deficit > 0:
                available = np.flatnonzero(self.eligible[:, j] & (used < self.La)).tolist()
                if available:
                    service = self.rng.choice(available)
                    amount = min(deficit, int(self.La[service] - used[service]))
                    T[service, j] += amount
                    used[service] += amount
                    deficit -= amount
                    continue
                queue, parent_task, parent_service = deque([j]), {j: None}, {}
                end = None
                while queue and end is None:
                    task = queue.popleft()
                    services = np.flatnonzero(self.eligible[:, task]).tolist()
                    self.rng.shuffle(services)
                    for service in services:
                        if service in parent_service:
                            continue
                        parent_service[service] = task
                        if used[service] < self.La[service]:
                            end = service
                            break
                        old_tasks = np.flatnonzero(T[service] > 0).tolist()
                        self.rng.shuffle(old_tasks)
                        for old_task in old_tasks:
                            if old_task not in parent_task:
                                parent_task[old_task] = service
                                queue.append(old_task)
                if end is None:
                    break
                used[end] += 1
                service = end
                while True:
                    task = parent_service[service]
                    T[service, task] += 1
                    if task == j:
                        break
                    previous = parent_task[task]
                    T[previous, task] -= 1
                    service = previous
                deficit -= 1
        return T

    def repair(self, individual):
        """统一需求/容量/资质修复；时间保持原硬约束，由选择过程处理。"""
        values = np.asarray(individual)
        if values.shape != (self.m, self.n) or not np.isfinite(values).all():
            raise ValueError('候选分配矩阵形状错误或包含非有限数值。')
        T = np.maximum(0, np.rint(values)).astype(int)
        T[~self.eligible] = 0
        # 先删除列超额，再只删除真正超载服务的实际行超额。
        for j in range(self.n):
            excess = max(0, int(T[:, j].sum() - self.L[j]))
            services = np.flatnonzero(T[:, j] > 0).tolist()
            self.rng.shuffle(services)
            for i in services:
                amount = min(excess, int(T[i, j]))
                T[i, j] -= amount
                excess -= amount
                if not excess:
                    break
        for i in range(self.m):
            excess = max(0, int(T[i].sum() - self.La[i]))
            tasks = np.flatnonzero(T[i] > 0).tolist()
            self.rng.shuffle(tasks)
            for j in tasks:
                amount = min(excess, int(T[i, j]))
                T[i, j] -= amount
                excess -= amount
                if not excess:
                    break
        return self._fill_demands(T)

    def La_check(self, individual):
        """兼容旧接口；回写候选矩阵，修复结果仍需最终约束检查。"""
        individual[:] = self.repair(individual)
        return individual

    def L_check(self, individual):
        return self.La_check(individual)

    def initialize_population(self):
        population = []
        for _ in range(self.pop_size):
            T = np.zeros((self.m, self.n), dtype=int)
            for j in range(self.n):
                services = np.flatnonzero(self.eligible[:, j])
                if len(services):
                    T[services, j] = random_partition(self.L[j], len(services), self.rng)
            population.append(self.repair(T))
        return population

    def constraint_details(self, T, fitness=None):
        """完整约束原因及归一化违反量；不改变质量目标和可行判定容差。"""
        completion = self.calculate_total_time(T) if fitness is None else -fitness[1]
        issues = allocation_issues(T, self.Q1, self.L, self.La, self.q, completion, self.t)
        total = max(1, int(self.L.sum()))
        if np.asarray(T).shape != self.Q1.shape or not np.isfinite(T).all():
            return dict(issues=issues, violation=float('inf'))
        amounts = dict(
            demand=float(np.abs(T.sum(axis=0) - self.L).sum()) / total,
            capacity=float(np.maximum(0, T.sum(axis=1) - self.La).sum()) / max(1, int(self.La.sum())),
            qualification=float(np.maximum(0, T[self.Q1 < self.q - 1e-9]).sum()) / total,
            integer=float((np.maximum(0, -T) + np.abs(T - np.rint(T))).sum()) / total,
            time=max(0.0, float(completion) - self.t - 1e-5) / max(1.0, self.t)
                 if np.isfinite(completion) else float('inf'))
        return dict(issues=issues, violation=sum(amounts.values()) if issues else 0.0, amounts=amounts)

    def dominates(self, ind_a, ind_b):
        return all(a >= b for a, b in zip(ind_a, ind_b)) and any(a > b for a, b in zip(ind_a, ind_b))

    def non_dominated_sort(self, fitness, violations=None):
        """可行解优先；不可行解按违反量；可行解按原两个搜索目标支配。"""
        size = len(fitness)
        if not size:
            return []
        F = np.asarray(fitness)
        cv = np.zeros(size) if violations is None else np.asarray(violations)
        objective_dom = (F[:, None, :] >= F[None, :, :]).all(axis=2) & (F[:, None, :] > F[None, :, :]).any(axis=2)
        feasible = cv == 0
        domination = ((feasible[:, None] & ~feasible[None, :])
                      | (~feasible[:, None] & ~feasible[None, :] & (cv[:, None] < cv[None, :]))
                      | (feasible[:, None] & feasible[None, :] & objective_dom))
        counts = domination.sum(axis=0)
        current = np.flatnonzero(counts == 0).tolist()
        fronts = []
        while current:
            fronts.append(current)
            counts[current] = -1
            counts -= domination[current].sum(axis=0)
            current = np.flatnonzero(counts == 0).tolist()
        return fronts

    def crowding_distance(self, fronts, fitness):
        distances = [0.0] * len(fitness)
        for front in fronts:
            if not front:
                continue
            for objective in range(len(fitness[0])):
                order = sorted(front, key=lambda index: fitness[index][objective])
                low, high = fitness[order[0]][objective], fitness[order[-1]][objective]
                if high == low:
                    continue
                distances[order[0]] = distances[order[-1]] = float('inf')
                for position in range(1, len(order) - 1):
                    distances[order[position]] += (fitness[order[position + 1]][objective]
                                                  - fitness[order[position - 1]][objective]) / (high - low)
        return distances

    def selection(self, pop, fronts, distances):
        selected = []
        target = min(self.pop_size, len(pop))
        for front in fronts:
            remaining = target - len(selected)
            if len(front) <= remaining:
                selected.extend(front)
            else:
                selected.extend(sorted(front, key=lambda index: distances[index], reverse=True)[:remaining])
            if len(selected) == target:
                break
        return [pop[index].copy() for index in selected]

    def _tournament(self, pop, ranks, distances):
        a, b = self.rng.sample(range(len(pop)), 2)
        key_a, key_b = (ranks[a], -distances[a]), (ranks[b], -distances[b])
        index = a if key_a < key_b else b if key_b < key_a else self.rng.choice((a, b))
        return pop[index]

    def crossover(self, parent1, parent2):
        """保留单点矩阵交叉，随后统一修复需求、容量、资质。"""
        if self.m * self.n < 2:
            return parent1.copy(), parent2.copy()
        point = self.rng.randint(1, self.m * self.n - 1)
        flat1, flat2 = parent1.reshape(-1), parent2.reshape(-1)
        child1 = np.concatenate((flat1[:point], flat2[point:])).reshape(self.m, self.n)
        child2 = np.concatenate((flat2[:point], flat1[point:])).reshape(self.m, self.n)
        return self.repair(child1), self.repair(child2)

    def mutate(self, individual, mutation_rate=None):
        """按个体概率交换同一任务两个合格服务的工作量，再修复容量。"""
        rate = self.mutation_rate if mutation_rate is None else mutation_rate
        T = individual.copy()
        if self.rng.random() < rate:
            tasks = [j for j in range(self.n) if np.any(T[:, j] > 0) and self.eligible[:, j].sum() >= 2]
            if tasks:
                j = self.rng.choice(tasks)
                i1 = self.rng.choice(np.flatnonzero((T[:, j] > 0) & self.eligible[:, j]).tolist())
                i2 = self.rng.choice([i for i in np.flatnonzero(self.eligible[:, j]).tolist() if i != i1])
                T[i1, j], T[i2, j] = T[i2, j], T[i1, j]
        return self.repair(T)

    def _assess_population(self, pop):
        fitness, details = [], []
        for T in pop:
            f = self.evaluate(T)
            detail = self.constraint_details(T, f)
            self.evaluations += 1
            fitness.append(f)
            details.append(detail)
            key = (detail['violation'], -f[0], -f[1])
            if self._closest_key is None or key < self._closest_key:
                self._closest_key, self.assignment = key, T.copy()
            if not detail['issues']:
                self.feasible_evaluations += 1
                if (self.best_solution is None
                        or (f[0], f[1]) > (self.best_objective, -self.best_completion_time)):
                    self.best_solution = T.copy()
                    self.best_objective, self.best_completion_time = f[0], -f[1]
        return fitness, details

    def _record(self, generation, details, offspring_details=None):
        counts = Counter(issue for detail in details for issue in detail['issues'])
        row = dict(generation=generation, population_size=len(details),
                   feasible_count=sum(not detail['issues'] for detail in details),
                   constraint_counts=dict(counts), min_violation=min(detail['violation'] for detail in details),
                   best_feasible_objective=self.best_objective, best_feasible_completion_time=self.best_completion_time,
                   evaluations=self.evaluations)
        if offspring_details is not None:
            row['offspring_feasible_count'] = sum(not detail['issues'] for detail in offspring_details)
            row['offspring_constraint_counts'] = dict(Counter(issue for detail in offspring_details for issue in detail['issues']))
        self.history.append(row)

    def run(self):
        """父子代合并的精英 NSGA-II；返回接口仍为 (pop,质量,毫秒)。"""
        self.rng.seed(self.seed)
        self._reset_records()
        start = perf_counter()
        pop = self.initialize_population()
        fitness, details = self._assess_population(pop)
        self._record(0, details)
        for generation in range(1, self.generations + 1):
            fronts = self.non_dominated_sort(fitness, [item['violation'] for item in details])
            distances = self.crowding_distance(fronts, fitness)
            ranks = [0] * len(pop)
            for rank, front in enumerate(fronts):
                for index in front:
                    ranks[index] = rank
            offspring = []
            while len(offspring) < self.pop_size:
                p1, p2 = self._tournament(pop, ranks, distances), self._tournament(pop, ranks, distances)
                if self.rng.random() < self.crossover_rate:
                    children = self.crossover(p1, p2)
                else:
                    children = p1.copy(), p2.copy()
                for child in children:
                    if len(offspring) == self.pop_size:
                        break
                    offspring.append(self.mutate(child))
            child_fitness, child_details = self._assess_population(offspring)
            combined, all_fitness, all_details = pop + offspring, fitness + child_fitness, details + child_details
            fronts = self.non_dominated_sort(all_fitness, [item['violation'] for item in all_details])
            distances = self.crowding_distance(fronts, all_fitness)
            pop = self.selection(combined, fronts, distances)
            # 环境选择后的重评用于诊断，不计作额外搜索评价。
            fitness = [self.evaluate(T) for T in pop]
            details = [self.constraint_details(T, f) for T, f in zip(pop, fitness)]
            self._record(generation, details, child_details)
        self.feasible_count = sum(not detail['issues'] for detail in details)
        self.solution_time_ms = (perf_counter() - start) * 1000
        if self.best_solution is None:
            self.failure_issues = self.constraint_details(self.assignment)['issues']
            raise SearchFailure('NSGA-II 在给定预算内未找到满足全部原模型约束的解；'
                                f'最终可行个体 {self.feasible_count}/{len(pop)}；最接近候选：'
                                + '；'.join(self.failure_issues))
        issues = allocation_issues(self.best_solution, self.Q1, self.L, self.La, self.q,
                                   self.best_completion_time, self.t)
        if issues:
            raise SearchFailure('NSGA-II 历史解未通过最终复核：' + '；'.join(issues))
        self.assignment = self.best_solution.copy()
        return pop, self.best_objective, int(round(self.solution_time_ms))

    def search_record(self):
        return dict(implementation='constraint_nsga2_v1', seed=self.seed,
                    pop_size=self.pop_size, generations=self.generations,
                    crossover_rate=self.crossover_rate, mutation_rate=self.mutation_rate,
                    probability_definition='交叉：每对父代；变异：每个子代，不是每个矩阵元素。',
                    evaluations=self.evaluations, feasible_evaluations=self.feasible_evaluations,
                    final_feasible_count=self.feasible_count, best_objective=self.best_objective,
                    best_completion_time=self.best_completion_time, solution_time_ms=self.solution_time_ms,
                    failure_issues=self.failure_issues, history=self.history)


def main(argv=None):
    """默认原30×30 SCOS-S1234四结构混合问题（t=2700）；图7、图8可显式选择。"""
    import argparse
    from ECARGO.runners.heuristic import load_instance, heuristic_environment
    from ECARGO.runtime import run_directory, save_instance, write_json
    from ECARGO.scenarios import (figure7, legacy_scenario, random_instance, seed_random,
                                  set_baseline_time, model_arguments, nsga_parameters)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', choices=('figure7', 'figure8', 'legacy'), default='legacy')
    parser.add_argument('--profile', choices=('paper', 'original'), default='paper', help='选择模型输入版本；NSGA-II 概率由独立搜索配置指定。')
    parser.add_argument('--instance-dir', help='严格复用已保存的单组输入及 t，优先于 scenario/profile。')
    parser.add_argument('--m', type=int, default=10, help='新图 8 输入的服务数，8—30。')
    parser.add_argument('--seed', type=int, help='输入与搜索的可复现种子；未传时生成并保存。')
    parser.add_argument('--pop-size', type=int, default=50)
    parser.add_argument('--generations', type=int, default=100)
    parser.add_argument('--crossover-rate', type=float)
    parser.add_argument('--mutation-rate', type=float)
    parser.add_argument('--quiet', action='store_true')
    parser.add_argument('--output-dir')
    args = parser.parse_args(argv)
    if args.seed is not None and args.seed < 0:
        parser.error('seed 必须非负。')
    if not 8 <= args.m <= 30:
        parser.error('新图 8 的 m 必须在 8—30。')
    seed = random.SystemRandom().randrange(2**32) if args.seed is None else args.seed
    if args.instance_dir:
        instance = load_instance(args.instance_dir)
    elif args.scenario == 'figure7':
        instance = figure7(args.profile)
    elif args.scenario == 'legacy':
        instance = legacy_scenario()
        instance['t'] = 2700  # 原 NSGA2 文件直接演示值，区别于其他 legacy 入口的 2000。
        instance['source'] = '旧 NSGA-II 30×30 四结构演示；不是论文图 7/8。'
    else:
        seed_random(seed)
        instance = random_instance(args.m, profile=args.profile)
        set_baseline_time(instance, msg=not args.quiet)
    parameters = nsga_parameters(args.profile)
    parameters.update(pop_size=args.pop_size, generations=args.generations)
    for key in ('crossover_rate', 'mutation_rate'):
        if getattr(args, key) is not None:
            parameters[key] = getattr(args, key)
    problem = NSGA2(*model_arguments(instance), **parameters, seed=seed)
    output = run_directory('heuristics/NSGA2', args.output_dir)
    save_instance(output, instance)
    write_json(output / 'run.json', dict(options=vars(args), actual_scenario=instance.get('scenario'),
               actual_profile=instance.get('profile'), seed=seed, nsga_parameters=parameters,
               parameter_source='nsga2_search_parameters.json；交叉率0.95、变异率0.1，与论文及用户最新要求一致。',
               environment=heuristic_environment()))
    print(f"NSGA-II: scenario={instance.get('scenario')}, seed={seed}, "
          f"crossover_rate={problem.crossover_rate}, mutation_rate={problem.mutation_rate}", flush=True)
    try:
        _, value, elapsed = problem.run()
    except SearchFailure as error:
        np.savetxt(output / 'failed_T.csv', problem.assignment, delimiter=',', fmt='%d')
        write_json(output / 'search.json', problem.search_record())
        write_json(output / 'result.json', dict(status='SearchFailed', error=str(error), objective=None,
                   solution_time_ms=problem.solution_time_ms))
        print(str(error))
        print('输入、失败候选与逐代统计保存至：', output)
        return 2
    np.savetxt(output / 'T.csv', problem.best_solution, delimiter=',', fmt='%d')
    write_json(output / 'search.json', problem.search_record())
    write_json(output / 'result.json', dict(status='Valid', objective=value,
               completion_time=problem.best_completion_time, solution_time_ms=elapsed,
               final_feasible_count=problem.feasible_count))
    print(f'目标函数：{value}\n完成时间：{problem.best_completion_time}\n运行时间：{elapsed}ms')
    print('结果与实际输入参数保存至：', output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
