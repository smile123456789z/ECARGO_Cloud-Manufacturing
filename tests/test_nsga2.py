"""NSGA-II 修复回归测试：模型公式、约束修复、精英选择、概率与诊断。"""
import itertools
import random
import unittest
from unittest.mock import patch

import numpy as np

from ECARGO.solvers.heuristics.nsga2 import NSGA2
from ECARGO.runtime import SearchFailure, allocation_issues
from ECARGO.scenarios import model_arguments, nsga_parameters, figure7


def simple(Q=None, L=None, La=None, t=100):
    Q = np.ones((3, 2)) if Q is None else np.asarray(Q)
    n = Q.shape[1]
    return dict(Q1=Q, Q2=np.ones(Q.shape), L=[1] * n if L is None else L,
                La=[10] * len(Q) if La is None else La, t=t, q=.5,
                P=[], cycle_time=1, parallel_subtasks=[0],
                sequential_subtasks=list(range(1, n)), selective_subtasks=[], loop_subtasks=[])


def make(instance, **options):
    defaults = dict(pop_size=6, generations=3, seed=7)
    defaults.update(options)
    return NSGA2(*model_arguments(instance), **defaults)


class NSGA2Repairs(unittest.TestCase):
    def assert_structural(self, problem, T):
        self.assertEqual(allocation_issues(T, problem.Q1, problem.L, problem.La, problem.q), [])

    def test_overload_counterexample(self):
        p = make(simple(L=[1, 2], La=[1, 1, 2]))
        T = np.array([[1, 0], [0, 2], [0, 0]])
        for seed in range(10):
            p.rng.seed(seed)
            repaired = p.La_check(T.copy())
            self.assert_structural(p, repaired)
            np.testing.assert_array_equal(repaired.sum(axis=0), [1, 2])

    def test_qualification_and_augmenting_path(self):
        p = make(simple(Q=[[.8, .8], [.8, .2]], La=[1, 1]))
        repaired = p.repair(np.array([[1, 0], [0, 0]]))
        np.testing.assert_array_equal(repaired, [[0, 1], [1, 0]])
        self.assert_structural(p, repaired)
        for seed in range(10):
            p.rng.seed(seed)
            population = p.initialize_population()
            for T in population:
                self.assert_structural(p, T)
                self.assert_structural(p, p.mutate(T, 1.0))
            for T in p.crossover(*population[:2]):
                self.assert_structural(p, T)
        self.assertEqual(repaired[1, 1], 0)

    def test_integer_demand_repair(self):
        p = make(simple(L=[2, 2], La=[1, 2, 2]))
        T = p.L_check(np.array([[-1., 3.3], [2.2, 0], [4., 0]]))
        self.assert_structural(p, T)

    def test_constraint_dominance_and_2n_selection(self):
        p = make(simple(), pop_size=2)
        fitness = [[1, -1], [0, -3], [2, -1], [2, -2]]
        fronts = p.non_dominated_sort(fitness, [0, 0, 0, .1])
        self.assertEqual(fronts[0], [2])
        self.assertEqual(fronts[-1], [3])
        distances = p.crowding_distance(fronts, fitness)
        self.assertEqual(len(distances), 4)
        population = [np.full((3, 2), i) for i in range(4)]
        selected = p.selection(population, fronts, distances)
        self.assertEqual(len(selected), 2)
        self.assertEqual(selected[0][0, 0], 2)
        self.assertFalse(any(np.isnan(d) for d in p.crowding_distance([[0, 1, 2, 3]], [[1., -1.]] * 4)))

    def test_probabilities_and_one_service(self):
        p = make(simple(Q=[[.5], [.5]], La=[1, 1]))
        self.assertEqual((p.crossover_rate, p.mutation_rate), (.95, .1))
        for profile in ('paper', 'original'):
            self.assertEqual(nsga_parameters(profile)['crossover_rate'], .95)
            self.assertEqual(nsga_parameters(profile)['mutation_rate'], .1)
        T = np.array([[1], [0]])
        with patch.object(p.rng, 'random', return_value=.09):
            np.testing.assert_array_equal(p.mutate(T), [[0], [1]])
        with patch.object(p.rng, 'random', return_value=.11):
            np.testing.assert_array_equal(p.mutate(T), T)
        for draw, count in ((.96, 0), (.94, 1)):
            p = make(simple(Q=[[.5], [.5]], La=[1, 1]), pop_size=2, generations=1)
            with patch.object(p.rng, 'random', return_value=draw), patch.object(p, 'crossover', wraps=p.crossover) as crossover:
                p.run()
                self.assertEqual(crossover.call_count, count)
        p = make(simple(Q=[[.5]], La=[1]))
        p.run()
        self.assert_structural(p, p.best_solution)

    def test_historical_feasible_archive(self):
        p = make(simple(Q=[[.5], [.8]], La=[1, 1], t=1), pop_size=2, generations=1)
        invalid = np.array([[0], [2]])
        with patch.object(p, 'selection', return_value=[invalid.copy(), invalid.copy()]):
            population, objective, _ = p.run()
        self.assertEqual(p.feasible_count, 0)
        self.assertEqual(objective, p.calculate_qualification(p.best_solution))
        self.assertEqual(allocation_issues(p.best_solution, p.Q1, p.L, p.La, p.q,
                         p.calculate_total_time(p.best_solution), p.t), [])
        self.assertGreater(p.feasible_evaluations, 0)

    def test_failure_diagnostics(self):
        for instance, reason in ((simple(Q=[[.2], [.2]]), '任务需求未全部满足'),
                                 (simple(Q=[[.5], [.5]], t=0), '完成时间超限或无效')):
            p = make(instance)
            with self.assertRaises(SearchFailure) as caught:
                p.run()
            self.assertIn(reason, str(caught.exception))
            self.assertIsNone(p.best_solution)
            self.assertIsNotNone(p.assignment)
            self.assertIn(reason, p.failure_issues)
            self.assertEqual(len(p.search_record()['history']), 4)

    def test_reproducible_seed_and_unchanged_inputs(self):
        instance = simple(L=[2, 2], La=[2, 2, 2])
        before = {key: np.array(value, copy=True) for key, value in instance.items() if key in ('Q1', 'Q2', 'L', 'La', 'P')}
        python_state, numpy_state = random.getstate(), np.random.get_state()
        a, b = make(instance), make(instance)
        result_a, result_b = a.run(), b.run()
        self.assertEqual(result_a[1], result_b[1])
        np.testing.assert_array_equal(a.best_solution, b.best_solution)
        self.assertEqual(a.history, b.history)
        self.assertEqual(random.getstate(), python_state)
        np.testing.assert_array_equal(np.random.get_state()[1], numpy_state[1])
        for key, value in before.items():
            np.testing.assert_array_equal(instance[key], value)

    def test_model_formula_and_feasible_set_exhaustive(self):
        import pulp
        import re
        from ECARGO.solvers.exact.s1234 import GMRA
        instance = dict(Q1=np.array([[.90,.85,.20,.88,.70,.50],[.65,.95,.80,.40,.92,.80],[.75,.60,.98,.93,.55,.85]]),
                        Q2=np.array([[7.,6.,2.,8.,5.,4.],[3.,8.,7.,2.,6.,5.],[5.,4.,9.,6.,4.,6.]]),
                        L=[1]*6, La=[2]*3, t=32., q=.5, P=[.3,.7], cycle_time=2,
                        parallel_subtasks=[0,1], sequential_subtasks=[2], selective_subtasks=[3,4], loop_subtasks=[5])
        p, reference, captured = make(instance), GMRA(*model_arguments(instance)), []
        class StopCapture(Exception):
            pass
        def capture(model, *args, **kwargs):
            captured.append(model)
            raise StopCapture()
        with patch.object(pulp.LpProblem, 'solve', capture):
            with self.assertRaises(StopCapture):
                reference.GMRA_solve(solver=object())
        model = captured[0]
        variables = {tuple(map(int, re.findall(r'\d+', v.name))): v for v in model.variables()}
        feasible_count, optimum = 0, -float('inf')
        for assignment in itertools.product(range(3), repeat=6):
            T = np.zeros((3, 6), dtype=int)
            for j, i in enumerate(assignment):
                T[i, j] = 1
            U, D = (instance['Q1'] * T).sum(axis=0), (instance['Q2'] * T).sum(axis=0)
            quality = (U[0]+U[1]+U[2]+U[5])/4 + .3*U[3] + .7*U[4]
            completion = max(D[0], D[1]) + D[2] + .3*D[3] + .7*D[4] + 2*D[5]
            for coords, variable in variables.items():
                variable.varValue = int(T[coords])
            feasible = not allocation_issues(T, p.Q1, p.L, p.La, p.q, completion, p.t)
            self.assertEqual(bool(model.valid(eps=1e-7)), feasible)
            self.assertEqual(p.constraint_details(T)['violation'] == 0, feasible)
            self.assertAlmostEqual(p.calculate_qualification(T), quality)
            self.assertAlmostEqual(pulp.value(model.objective), quality)
            self.assertAlmostEqual(p.calculate_total_time(T), completion)
            if feasible:
                feasible_count += 1
                optimum = max(optimum, quality)
        self.assertEqual(feasible_count, 31)
        p.run()
        self.assertLessEqual(p.best_objective, optimum + 1e-10)


if __name__ == '__main__':
    unittest.main(verbosity=2)
