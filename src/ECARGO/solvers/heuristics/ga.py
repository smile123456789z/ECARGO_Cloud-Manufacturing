# ================ 详细中文说明（2026-11-20，仅注释） ================
# 文件：ECARGO/GA_S1234.py
# 职责：新增单目标遗传算法：随机键编码、锦标赛选择、均匀交叉、变异和精英保留。
# 输入：同一 S1234 模型输入及六项 GA 超参数、seed。
# 输出：run/solve 返回 (整数 T,原质量目标,浮点毫秒)；保存历史最佳可行解。
# 求解器：核心搜索仅依赖 NumPy 和标准库，不调用 Gurobi/PuLP。
# 随机与场景：局部 RNG；固定输入、参数和 seed 时分配可复现，运行耗时不保证相同。
# 说明：本轮只更正/增加#注释；完整目录、接口和运行命令见项目文件完整说明.md。
"""图 8 SCOS-S1234 的单目标遗传算法；原目标/约束不变，不调用 Gurobi。"""
from time import perf_counter

import numpy as np

from ECARGO.solvers.heuristics.common import S1234Search


# 类 GA：继承S1234Search共用模型评价，仅实现自己的搜索策略。
class GA(S1234Search):
    # --- GA.__init__ ---
    # 保存构造参数并建立本对象需要的状态；构造本身不等于完成一次求解。
    # 参数 pop_size：每代个体数。
    # 参数 generations：GA/NSGA-II 的迭代代数。
    # 参数 crossover_rate：每次子代创建执行交叉的概率。
    # 参数 mutation_rate：每个个体执行该文件变异操作的概率。
    # 参数 tournament_size：每次父代选择随机抽取的候选数。
    # 参数 elite_count：下一代直接保留的最优个体数。
    # 参数 seed：随机种子；未指定时按相应入口的随机策略生成或保持。
    # 参数 args：十二项S1234模型位置参数。
    # 返回/副作用：不返回计算解；状态保存在对象属性。
    def __init__(self, *args, pop_size=50, generations=100, crossover_rate=0.95,
                 mutation_rate=0.1, tournament_size=3, elite_count=1, seed=None):
        super().__init__(*args, seed=seed)
        if pop_size < 2 or generations < 0 or not 1 <= tournament_size <= pop_size:
            raise ValueError("种群至少 2、代数非负、锦标赛规模在 [1,pop_size] 内。")
        if not 0 <= elite_count < pop_size or not all(
                np.isfinite(rate) and 0 <= rate <= 1 for rate in (crossover_rate, mutation_rate)):
            raise ValueError("精英数在 [0,pop_size) 内；交叉/变异率在 [0,1] 内。")
        self.pop_size, self.generations = pop_size, generations
        self.crossover_rate, self.mutation_rate = crossover_rate, mutation_rate
        self.tournament_size, self.elite_count = tournament_size, elite_count

    # --- GA.run ---
    # 执行初始化和迭代搜索，选择满足原约束的最佳结果并记录实际耗时。
    # 返回/副作用：run/solve 返回 (整数 T,原质量目标,浮点毫秒)；保存历史最佳可行解。
    def run(self):
        start = perf_counter()
        # 初始随机键均匀采样，不注入 Gurobi 或 Greedy 已知分配。
        population = self.rng.random((self.pop_size, self.dimension))
        # 解码及约束评价计入搜索时间；初始与每代都评价全部种群。
        evaluated = [self.evaluate(keys) for keys in population]
        best = min(evaluated, key=lambda item: item[0])
        self.record(0, best)
        for generation in range(1, self.generations + 1):
            # 按可行性优先、质量最大化排序，精英直接复制到下一代。
            order = sorted(range(self.pop_size), key=lambda i: evaluated[i][0])
            offspring = [population[i].copy() for i in order[:self.elite_count]]

            # --- GA.run.parent ---
            # 锦标赛父代选择：每次从种群随机抽取 tournament_size 个候选。
            # 按同一约束优先排序选择最优候选，返回随机键向量；调用方再复制。
            def parent():
                candidates = self.rng.choice(self.pop_size, self.tournament_size, replace=False)
                winner = min(candidates, key=lambda i: evaluated[i][0])
                return population[winner]

            while len(offspring) < self.pop_size:
                child, other = parent().copy(), parent()
                if self.rng.random() < self.crossover_rate:
                    # 均匀交叉的每维交换概率为 0.5；0.95 是执行整次交叉的概率。
                    mask = self.rng.random(self.dimension) < 0.5
                    child[mask] = other[mask]  # 均匀交叉随机键。
                # 0.1 表示每个子代的变异概率，一次仅重置一个原子单位的整行键。
                if self.rng.random() < self.mutation_rate:
                    if self.unit_count:
                        unit = int(self.rng.integers(self.unit_count))
                        row = slice(unit * (self.m + 1), (unit + 1) * (self.m + 1))
                        child[row] = self.rng.random(self.m + 1)
                    else:
                        child[:] = self.rng.random(self.dimension)
                offspring.append(child)
            population = np.asarray(offspring)
            # 解码及约束评价计入搜索时间；初始与每代都评价全部种群。
            evaluated = [self.evaluate(keys) for keys in population]
            current = min(evaluated, key=lambda item: item[0])
            # 保存历史最优，即使后续种群变差也不会丢失此前可行解。
            if current[0] < best[0]:
                best = current
            self.record(generation, best)
        return self.finish(best, start)

    solve = run


# 直接运行入口：仅在作为脚本执行时触发；被其他模块导入不会自动跑实验。
# 入口行为：同一 S1234 模型输入及六项 GA 超参数、seed。；run/solve 返回 (整数 T,原质量目标,浮点毫秒)；保存历史最佳可行解。
def main():
    from ECARGO.runners.heuristic import main
    raise SystemExit(main("GA"))


if __name__ == "__main__":
    main()
