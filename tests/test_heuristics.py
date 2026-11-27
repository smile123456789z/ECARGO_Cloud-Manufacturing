# ================ 详细中文说明（2026-11-20，仅注释） ================
# 文件：ECARGO/verify_heuristics.py
# 职责：新增 GA/PSO 的独立穷举、约束、随机复现和输入保护测试。
# 输入：固定小型四结构实例，穷举 3^6 原子分配，另有边界及失败实例。
# 输出：五项 unittest 结果及 outputs/validation/ga_pso_audit/verification.json。
# 求解器：导入和搜索期间禁止 PuLP/Gurobi；不需要许可证。
# 随机与场景：种子固定；测试不证明大型随机问题上总能找到全局最优。
# 说明：本轮只更正/增加#注释；完整目录、接口和运行命令见项目文件完整说明.md。
"""GA/PSO 回归验证：独立穷举真值、整数约束、不可行输入与可复现性。"""
import builtins
import itertools
import random
import unittest
from unittest.mock import patch

import numpy as np


from ECARGO.runtime import OUTPUT_DIR, SearchFailure, allocation_issues, write_json
from ECARGO.scenarios import model_arguments

# 禁止求解器导入：验证新算法自身只需要 NumPy 和标准库。
original_import = builtins.__import__


# --- no_solver_import ---
# 拦截 PuLP/Gurobi 导入，证明新增算法不依赖求解器执行搜索。
# 参数 name：模块导入名。
# 参数 args：入口解析后的选项或透明转发参数。
# 参数 kwargs：本函数使用的参数，含义由调用处与文件头给出。
# 返回/副作用：原 Python 导入结果，遇求解器模块抛 AssertionError。
def no_solver_import(name, *args, **kwargs):
    if name.split(".")[0] in ("pulp", "gurobipy"):
        raise AssertionError("GA/PSO 不应导入求解器：" + name)
    return original_import(name, *args, **kwargs)


with patch("builtins.__import__", no_solver_import):
    from ECARGO.solvers.heuristics.ga import GA
    from ECARGO.solvers.heuristics.pso import PSO


# --- example ---
# 构造固定小型四结构实例供独立穷举与 GA/PSO 对照。
# 返回/副作用：固定测试 instance。
def example():
    return dict(Q1=np.array([[.90, .85, .20, .88, .70],
                             [.65, .95, .80, .40, .92],
                             [.75, .60, .98, .93, .55]]),
                Q2=np.array([[7., 6., 2., 8., 5.], [3., 8., 7., 2., 6.], [5., 4., 9., 6., 4.]]),
                L=[2, 1, 1, 1, 1], La=[2, 2, 2], t=34., q=.5, P=[1.], cycle_time=2,
                parallel_subtasks=[0, 1], sequential_subtasks=[2],
                selective_subtasks=[3], loop_subtasks=[4])


# --- independent_metrics ---
# 用独立逐项求和计算质量和结构时间，避免直接复制被测评价函数。
# 参数 T：m×n 资源分配矩阵，元素表示原子工作量数量。
# 参数 instance：统一模型输入字典；包含 Q1/Q2/L/La/t/q/P/结构/循环次数。
# 返回/副作用：(质量目标,任务完成时间)。
def independent_metrics(T, instance):
    Q, Qt = instance["Q1"], instance["Q2"]
    J1, J2, J3, J4 = (instance[key] for key in
                       ("parallel_subtasks", "sequential_subtasks", "selective_subtasks", "loop_subtasks"))
    nonselective = J1 + J2 + J4
    objective = sum(Q[i, j] * T[i, j] for i in range(len(Q)) for j in nonselective) / len(nonselective)
    objective += sum(instance["P"][k] * Q[i, j] * T[i, j]
                     for k, j in enumerate(J3) for i in range(len(Q)))
    completion = max(sum(Qt[i, j] * T[i, j] for i in range(len(Q))) for j in J1)
    completion += sum(Qt[i, j] * T[i, j] for i in range(len(Q)) for j in J2)
    completion += sum(instance["P"][k] * Qt[i, j] * T[i, j]
                      for k, j in enumerate(J3) for i in range(len(Q)))
    completion += instance["cycle_time"] * sum(Qt[i, j] * T[i, j] for i in range(len(Q)) for j in J4)
    return objective, completion


# --- brute_force ---
# 穷举全部原子单位服务选择，过滤约束后得到小实例的真实最优质量。
# 参数 instance：统一模型输入字典；包含 Q1/Q2/L/La/t/q/P/结构/循环次数。
# 返回/副作用：(穷举最优质量,有效原子分配个数)。
def brute_force(instance):
    units = np.repeat(np.arange(len(instance["L"])), instance["L"])
    best, feasible_count = -np.inf, 0
    for assignment in itertools.product(range(len(instance["La"])), repeat=len(units)):
        T = np.zeros_like(instance["Q1"], dtype=int)
        for i, j in zip(assignment, units):
            T[i, j] += 1
        if np.any(T.sum(axis=1) > instance["La"]) or np.any((T > 0) & (instance["Q1"] < instance["q"])):
            continue
        objective, completion = independent_metrics(T, instance)
        if completion <= instance["t"]:
            best = max(best, objective)
            feasible_count += 1
    return best, feasible_count


# 类 HeuristicTests：unittest测试容器，覆盖原模型及随机行为的必要性质。
class HeuristicTests(unittest.TestCase):
    # --- HeuristicTests.test_four_structures_against_exhaustive_optimum ---
    # 两种算法、两种固定种子对照穷举真值，并检查全部原约束及评价预算。
    # 返回/副作用：无业务返回；断言失败会使该项unittest失败。
    def test_four_structures_against_exhaustive_optimum(self):
        instance = example()
        optimum, count = brute_force(instance)
        self.assertGreater(count, 0)
        for implementation in (GA, PSO):
            for seed in (7, 123):
                with self.subTest(method=implementation.__name__, seed=seed):
                    options = dict(pop_size=30, generations=40) if implementation is GA else dict(swarm_size=30, iterations=40)
                    problem = implementation(*model_arguments(instance), seed=seed, **options)
                    with patch("builtins.__import__", no_solver_import):
                        T, value, elapsed = problem.run()
                    self.assertAlmostEqual(value, optimum, places=10)
                    expected_value, completion = independent_metrics(T, instance)
                    self.assertAlmostEqual(value, expected_value)
                    self.assertEqual([], allocation_issues(T, instance["Q1"], instance["L"], instance["La"],
                                                          instance["q"], completion, instance["t"]))
                    self.assertTrue(np.all(T <= np.minimum(np.array(instance["La"])[:, None], instance["L"])))
                    self.assertGreaterEqual(elapsed, 0)
                    self.assertEqual(problem.evaluations, 30 * 41)
                    self.assertTrue(all(a["objective"] <= b["objective"] + 1e-10
                                        for a, b in zip(problem.history, problem.history[1:])
                                        if a["feasible"] and b["feasible"]))

    # --- HeuristicTests.test_same_seed_repeats_solution_without_changing_input ---
    # 核对相同输入/种子/参数得到相同 T，并确认 Q/Q2 没有被搜索修改。
    # 返回/副作用：无业务返回；断言失败会使该项unittest失败。
    def test_same_seed_repeats_solution_without_changing_input(self):
        instance = example()
        old_Q, old_Qt = instance["Q1"].copy(), instance["Q2"].copy()
        for implementation in (GA, PSO):
            options = dict(pop_size=8, generations=5) if implementation is GA else dict(swarm_size=8, iterations=5)
            first = implementation(*model_arguments(instance), seed=123, **options)
            second = implementation(*model_arguments(instance), seed=123, **options)
            T1, value1, _ = first.run()
            T2, value2, _ = second.run()
            np.testing.assert_array_equal(T1, T2)
            self.assertEqual(value1, value2)
        np.testing.assert_array_equal(old_Q, instance["Q1"])
        np.testing.assert_array_equal(old_Qt, instance["Q2"])

    # --- HeuristicTests.test_no_capacity_or_time_relaxation_on_failure ---
    # 容量不足或 t=0 时要求 SearchFailure，而不是放宽约束返回解。
    # 返回/副作用：无业务返回；断言失败会使该项unittest失败。
    def test_no_capacity_or_time_relaxation_on_failure(self):
        for condition in ("capacity", "time"):
            instance = example()
            instance["La"] = [1, 1, 1] if condition == "capacity" else instance["La"]
            instance["t"] = 0 if condition == "time" else instance["t"]
            for implementation in (GA, PSO):
                options = dict(pop_size=4, generations=2) if implementation is GA else dict(swarm_size=4, iterations=2)
                problem = implementation(*model_arguments(instance), seed=9, **options)
                with self.assertRaises(SearchFailure):
                    problem.run()
                self.assertIsNone(problem.best_solution)
                self.assertIsNotNone(problem.assignment)

    # --- HeuristicTests.test_capacity_augmentation_and_qualification_boundary ---
    # 验证容量增广转移与 Q 等于 q 的可分配边界。
    # 返回/副作用：无业务返回；断言失败会使该项unittest失败。
    def test_capacity_augmentation_and_qualification_boundary(self):
        instance = dict(Q1=np.array([[.5, .8], [.9, .2]]), Q2=np.ones((2, 2)),
                        L=[1, 1], La=[1, 1], t=2., q=.5, P=[], cycle_time=1,
                        parallel_subtasks=[0], sequential_subtasks=[1], selective_subtasks=[], loop_subtasks=[])
        problem = GA(*model_arguments(instance), pop_size=3, generations=0, seed=1)
        # 先把 ST1 给 CS1，ST2 只能使用 CS1；解码须把 ST1 转移到 CS2。
        T = problem.decode(np.array([[.9, .1, .0], [.9, .1, 1.]]).ravel())
        np.testing.assert_array_equal(T, [[0, 1], [1, 0]])
        instance["Q1"][:] = [[.5, .2], [.2, .5]]
        problem = GA(*model_arguments(instance), pop_size=3, generations=0, seed=1)
        T, _, _ = problem.run()
        np.testing.assert_array_equal(T, [[1, 0], [0, 1]])

    # --- HeuristicTests.test_atomic_splits_and_global_random_state_are_preserved ---
    # 验证同一任务可整数拆分，并且 GA/PSO 不消耗原全局随机流。
    # 返回/副作用：无业务返回；断言失败会使该项unittest失败。
    def test_atomic_splits_and_global_random_state_are_preserved(self):
        instance = dict(Q1=np.full((2, 2), .8), Q2=np.ones((2, 2)), L=[2, 2], La=[2, 2],
                        t=4., q=.5, P=[], cycle_time=1, parallel_subtasks=[0],
                        sequential_subtasks=[1], selective_subtasks=[], loop_subtasks=[])
        problem = GA(*model_arguments(instance), pop_size=3, generations=1, seed=123)
        # 同一任务的两个原子单位使用不同服务，证明编码不限制为整列单一服务。
        keys = np.array([[.9, .1, .0], [.1, .9, .2], [.9, .1, .4], [.1, .9, .6]])
        np.testing.assert_array_equal(problem.decode(keys.ravel()), [[1, 1], [1, 1]])
        expected_np = np.random.RandomState(42).random_sample(5)
        expected_python = random.Random(42).random()
        np.random.seed(42)
        random.seed(42)
        problem.run()
        PSO(*model_arguments(instance), swarm_size=3, iterations=1, seed=123).run()
        np.testing.assert_array_equal(np.random.random(5), expected_np)
        self.assertEqual(random.random(), expected_python)


# 直接运行入口：仅在作为脚本执行时触发；被其他模块导入不会自动跑实验。
# 入口行为：固定小型四结构实例，穷举 3^6 原子分配，另有边界及失败实例。；五项 unittest 结果及 outputs/validation/ga_pso_audit/verification.json。
if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(HeuristicTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    write_json(OUTPUT_DIR / "validation/ga_pso_audit/verification.json",
               dict(tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                    passed=result.wasSuccessful(), ground_truth="穷举全部 3^6 个原子分配；无求解器"))
    raise SystemExit(0 if result.wasSuccessful() else 1)
