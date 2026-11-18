from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pulp


BASE_DIR = Path(__file__).resolve().parent
QUALITY_CSV = BASE_DIR / "制式机床任务服务质量评分表.csv"
TIME_CSV = BASE_DIR / "Q2_time_simulated.csv"
RESULT_CSV = BASE_DIR / "SCOS1234_T.csv"


class GMRA:
    def __init__(
        self,
        Q1,
        Q2,
        L,
        La,
        t,
        q,
        P,
        cycle_time,
        parallel_subtasks,
        sequential_subtasks,
        selective_subtasks,
        loop_subtasks,
    ):
        self.Q1 = Q1
        self.Q2 = Q2
        self.L = np.asarray(L, dtype=float)
        self.La = np.asarray(La, dtype=float)
        self.t = float(t)
        self.q = float(q)
        self.m, self.n = Q1.shape
        self.J1 = list(parallel_subtasks)
        self.J2 = list(sequential_subtasks)
        self.J3 = list(selective_subtasks)
        self.J4 = list(loop_subtasks)
        self.c = float(cycle_time)
        self.P = np.asarray(P, dtype=float)
        self._validate_inputs()

    def _validate_inputs(self):
        if self.Q2.shape != self.Q1.shape:
            raise ValueError(f"Q1 shape {self.Q1.shape} does not match Q2 shape {self.Q2.shape}.")
        if len(self.L) != self.n:
            raise ValueError(f"L length {len(self.L)} does not match task count {self.n}.")
        if len(self.La) != self.m:
            raise ValueError(f"La length {len(self.La)} does not match service count {self.m}.")
        if len(self.P) != len(self.J3):
            raise ValueError("P length must match the number of selective subtasks.")
        if len(self.P) and not np.isclose(np.sum(self.P), 1.0):
            raise ValueError("Selection probabilities P must sum to 1.")

    def calculate_total_time(self, T):
        total_time = np.zeros(len(self.J1) if self.J1 else 1)

        for path_index, task_index in enumerate(self.J1):
            total_time[path_index] += np.sum(self.Q2[:, task_index] * T[:, task_index])

        if self.J2:
            total_time += np.sum(self.Q2[:, self.J2] * T[:, self.J2])

        if self.J3:
            selective_time = np.sum(np.sum(self.Q2[:, self.J3] * T[:, self.J3], axis=0) * self.P)
            total_time += selective_time

        if self.J4:
            loop_time = np.sum(self.Q2[:, self.J4] * T[:, self.J4]) * self.c
            total_time += loop_time

        return total_time

    def GMRA_solve(self):
        magent = range(self.m)
        nrole = range(self.n)

        problem = pulp.LpProblem("GMRATC_S1234_Case_Study", sense=pulp.LpMaximize)
        x_ij = pulp.LpVariable.dicts("x_ij", (magent, nrole), cat="Integer", lowBound=0)

        base_tasks = self.J1 + self.J2 + self.J4
        if not base_tasks and not self.J3:
            raise ValueError("At least one task structure set must be non-empty.")

        objective_terms = []
        if base_tasks:
            objective_terms.append(
                pulp.lpSum(
                    pulp.lpSum(self.Q1[i, j] * x_ij[i][j] for i in magent)
                    for j in base_tasks
                )
                / len(base_tasks)
            )
        if self.J3:
            objective_terms.append(
                pulp.lpSum(
                    pulp.lpSum(self.Q1[i, j3] * x_ij[i][j3] for i in magent) * self.P[p_index]
                    for p_index, j3 in enumerate(self.J3)
                )
            )
        problem += pulp.lpSum(objective_terms)

        if self.J1:
            for j1 in self.J1:
                problem += (
                    pulp.lpSum(self.Q2[i, j1] * x_ij[i][j1] for i in magent)
                    + pulp.lpSum(
                        pulp.lpSum(self.Q2[i, j2] * x_ij[i][j2] for i in magent)
                        for j2 in self.J2
                    )
                    + pulp.lpSum(
                        pulp.lpSum(self.Q2[i, j3] * x_ij[i][j3] for i in magent) * self.P[p_index]
                        for p_index, j3 in enumerate(self.J3)
                    )
                    + pulp.lpSum(
                        pulp.lpSum(self.Q2[i, j4] * x_ij[i][j4] for i in magent)
                        for j4 in self.J4
                    )
                    * self.c
                    <= self.t
                )
        else:
            problem += (
                pulp.lpSum(
                    pulp.lpSum(self.Q2[i, j2] * x_ij[i][j2] for i in magent)
                    for j2 in self.J2
                )
                + pulp.lpSum(
                    pulp.lpSum(self.Q2[i, j3] * x_ij[i][j3] for i in magent) * self.P[p_index]
                    for p_index, j3 in enumerate(self.J3)
                )
                + pulp.lpSum(
                    pulp.lpSum(self.Q2[i, j4] * x_ij[i][j4] for i in magent)
                    for j4 in self.J4
                )
                * self.c
                <= self.t
            )

        for j in nrole:
            problem += pulp.lpSum(x_ij[i][j] for i in magent) == self.L[j]

        for i in magent:
            problem += pulp.lpSum(x_ij[i][j] for j in nrole) <= self.La[i]
            for j in nrole:
                problem += self.Q1[i, j] * x_ij[i][j] >= self.q * x_ij[i][j]

        solver_name = self._solve(problem)
        status = pulp.LpStatus[problem.status]
        if status != "Optimal":
            raise RuntimeError(f"Solver returned status {status}.")

        T = np.zeros((self.m, self.n))
        for i in magent:
            for j in nrole:
                value = x_ij[i][j].varValue
                if value is None:
                    raise RuntimeError(f"Missing decision value for service {i}, task {j}.")
                T[i, j] = value

        completion_time = max(self.calculate_total_time(T))
        solution_time = int(round(problem.solutionTime * 1000))
        return T, pulp.value(problem.objective), completion_time, solution_time, solver_name, status

    @staticmethod
    def _solve(problem):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                gurobi = pulp.GUROBI(msg=False)
                if gurobi.available():
                    problem.solve(gurobi)
                    return "GUROBI"
        except Exception:
            pass

        cbc = pulp.PULP_CBC_CMD(msg=False)
        if cbc.available():
            problem.solve(cbc)
            return "PULP_CBC_CMD"

        cplex = pulp.CPLEX_CMD(msg=False)
        if cplex.available():
            problem.solve(cplex)
            return "CPLEX_CMD"

        raise RuntimeError("No available PuLP solver found.")


def read_matrix_csv(path, index=None, columns=None):
    matrix = pd.read_csv(path, index_col=0)
    matrix = matrix.dropna(axis=1, how="all")
    if index is not None or columns is not None:
        matrix = matrix.reindex(index=index, columns=columns)
    if matrix.isna().any().any():
        raise ValueError(f"{path.name} contains missing values after alignment.")
    return matrix


def print_matrix(name, matrix):
    print(f"{name} =")
    print(matrix.round(2).to_string())


if __name__ == "__main__":
    Q1_df = read_matrix_csv(QUALITY_CSV)
    Q2_df = read_matrix_csv(TIME_CSV, index=Q1_df.index, columns=Q1_df.columns)

    Q1 = Q1_df.to_numpy(dtype=float)
    Q2 = Q2_df.to_numpy(dtype=float)

    L = [10] * 10
    La = [10, 20, 5, 5, 15, 10, 20, 20, 15, 10]
    t = 580
    q = 0.5
    P = []
    cycle_time = 1

    parallel_subtasks = [1, 2, 3]
    selective_subtasks = []
    loop_subtasks = []
    sequential_subtasks = [
        j for j in range(Q1.shape[1])
        if j not in set(parallel_subtasks + selective_subtasks + loop_subtasks)
    ]

    print("Case setup:")
    print(f"L = {L}")
    print(f"La = {La}")
    print(f"t = {t}")
    print(f"q = {q}")
    print(f"P = {P}")
    print(f"cycle_time = {cycle_time}")
    print(f"parallel_subtasks(0-based) = {parallel_subtasks}")
    print(f"sequential_subtasks(0-based) = {sequential_subtasks}")
    print(f"selective_subtasks(0-based) = {selective_subtasks}")
    print(f"loop_subtasks(0-based) = {loop_subtasks}")

    GRA_Problem = GMRA(
        Q1,
        Q2,
        L,
        La,
        t,
        q,
        P,
        cycle_time,
        parallel_subtasks,
        sequential_subtasks,
        selective_subtasks,
        loop_subtasks,
    )
    T, objective_value, completion_time, solution_time, solver_name, status = GRA_Problem.GMRA_solve()

    T_df = pd.DataFrame(T, index=Q1_df.index, columns=Q1_df.columns)
    T_df.to_csv(RESULT_CSV, encoding="utf-8-sig")

    print_matrix("Q1", Q1_df)
    print_matrix("Q2", Q2_df)
    print_matrix("T", T_df)
    print("Solver =", solver_name)
    print("Status =", status)
    print("Average GMRA =", objective_value)
    print("Completion Time =", completion_time)
    print("Solution Time =", solution_time, "ms")
    print("Result CSV =", RESULT_CSV)
