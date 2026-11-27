# ================ 详细中文说明（2026-11-20，仅注释） ================
# 文件：ECARGO/experiments/GMRTC_S1234_Experiment.py
# 职责：图 8 五方法比较：Gurobi、NSGA2、Greedy、GA、PSO 共用逐组输入。
# 输入：默认 m=8,10,...,30，每档 50 组；可复用旧 input-run 和指定方法。
# 输出：逐组原始 CSV、质量/时间/精度统计、成功率、矩阵、参数与比较 PNG。
# 求解器：Gurobi 作为参照和基准 t；四种启发式各自搜索，失败单独记录。
# 随机与场景：NSGA-II/GA/PSO 使用独立且可追踪的局部 RNG；复用 input-run 保证输入相同。
# 说明：本轮只更正/增加#注释；完整目录、接口和运行命令见项目文件完整说明.md。
"""论文图 8：原三方法及新增 GA、PSO 比较；Gurobi 保留为精度参照。"""
from pathlib import Path

import argparse
import random
from time import perf_counter
import numpy as np
import pandas as pd
import pulp

from ECARGO.solvers.heuristics.nsga2 import NSGA2
from ECARGO.solvers.heuristics.greedy import Greedy
from ECARGO.solvers.exact.s1234 import GMRA
from ECARGO.solvers.heuristics.ga import GA
from ECARGO.solvers.heuristics.pso import PSO
from ECARGO.runners.heuristic import load_instance
from ECARGO.solvers.heuristics.common import ga_parameters, pso_parameters
from ECARGO.runtime import (OUTPUT_DIR, allocation_issues, environment_record,
                            run_directory, save_instance, write_json)
from ECARGO.scenarios import (FIGURE8, random_instance, seed_random,
                              set_baseline_time, model_arguments, nsga_parameters, total_time)

METHODS = ("Gurobi", "NSGA2", "Greedy", "GA", "PSO")


# --- calculate_total_time ---
# 按并行最长、串行累加、选择概率及循环次数计算资源加权任务完成时间。
# 参数 T：m×n 资源分配矩阵，元素表示原子工作量数量。
# 参数 Q2：m×n 单位资源耗时矩阵，要求正且有限。
# 参数 J1：并行任务索引。
# 参数 J2：串行任务索引。
# 参数 J3：选择任务索引。
# 参数 J4：循环任务索引。
# 参数 c：循环执行次数，不是时间量。
# 参数 P：与选择任务列表顺序对应的概率向量。
# 返回/副作用：float 任务完成时间标量。
def calculate_total_time(T, Q2, J1, J2, J3, J4, c, P):
    return total_time(T, dict(Q2=Q2, parallel_subtasks=J1, sequential_subtasks=J2,
                             selective_subtasks=J3, loop_subtasks=J4, cycle_time=c, P=P))


# --- statistics ---
# 仅使用全部所选方法均 Valid 的同一批组计算时间和相对 Gurobi 精度。
# 参数 rows：已运行组的结果记录字典列表。
# 参数 methods：参与比较的方法名称序列。
# 返回/副作用：(时间统计 DataFrame,精度统计 DataFrame)。
def statistics(rows, methods=METHODS):
    frame = pd.DataFrame(rows)
    times, precision = [], []
    for m, samples in frame.groupby("m", sort=True):
        # 用所选方法均有效的同一批输入比较，并明确记录样本数。
        mask = np.ones(len(samples), dtype=bool)
        for method in methods:
            # 配对样本必须在全部所选算法中有效，避免不同算法使用不同输入比较均值。
            mask &= samples[method + "_status"].eq("Valid").to_numpy()
        valid = samples.loc[mask]
        time_row = dict(m=int(m), Valid_groups=len(valid), Attempted_groups=len(samples))
        precision_row = dict(time_row)
        for method in methods:
            time_values = valid[method + "_time_ms"].astype(float)
            # 精度定义为启发式质量/Gurobi质量，Gurobi参照按当前求解容差求得。
            ratios = valid[method + "_objective"].astype(float) / (valid["Gurobi_objective"].astype(float) + 1e-10)
            # 参照模型直接优化原质量目标；其余方法均收到同一 model_arguments。
            if method == "Gurobi":
                ratios = pd.Series(np.ones(len(valid)), dtype=float)
            for label, function in (("min", "min"), ("mean", "mean"), ("max", "max")):
                time_row[method + "_" + label] = getattr(time_values, function)()
                precision_row[method + "_" + label] = getattr(ratios, function)()
        times.append(time_row)
        precision.append(precision_row)
    return pd.DataFrame(times), pd.DataFrame(precision)


# --- plot_results ---
# 绘制配对平均耗时和相对精度；先保存 PNG，show=True 时等待关闭窗口。
# 参数 times：各规模的配对算法毫秒统计 DataFrame。
# 参数 precision：各规模的配对相对质量统计 DataFrame。
# 参数 output：保存比较 PNG 的路径。
# 参数 show：是否 plt.show；True 会等待窗口关闭。
# 参数 methods：参与比较的方法名称序列。
# 返回/副作用：None；生成 PNG 并按 show 设置显示。
def plot_results(times, precision, output, show=True, methods=None):
    import matplotlib.pyplot as plt
    display_names = {
        "Gurobi": "Proposed approach",
        "NSGA2": "NSGA-II approach",
        "Greedy": "Greedy approach",
        "GA": "GA approach",
        "PSO": "PSO approach",
    }
    if methods is None:
        methods = [method for method in METHODS if method + "_mean" in times.columns
                   and method + "_mean" in precision.columns]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for method, marker in zip(methods, ("D", "o", "*", "s", "^")):
        axes[0].plot(times["m"], times[method + "_mean"], marker=marker, label=display_names.get(method, method))
        axes[1].plot(precision["m"], precision[method + "_mean"], marker=marker, label=display_names.get(method, method))
    axes[0].set(xlabel="m", ylabel="time (ms)")
    axes[1].set(xlabel="m", ylabel="precision")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    if show:
        plt.show()
    plt.close(fig)


# --- additional_statistics ---
# 保存配对质量 min/mean/max，并另报每算法自身有效组的成功率。
# 参数 rows：已运行组的结果记录字典列表。
# 参数 methods：参与比较的方法名称序列。
# 返回/副作用：(配对质量 DataFrame,各方法成功率 DataFrame)。
def additional_statistics(rows, methods):
    frame = pd.DataFrame(rows)
    objectives, per_method = [], []
    for m, samples in frame.groupby("m", sort=True):
        mask = samples[[method + "_status" for method in methods]].eq("Valid").all(axis=1)
        paired = samples.loc[mask]
        row = dict(m=int(m), Valid_groups=len(paired), Attempted_groups=len(samples))
        for method in methods:
            for label in ("min", "mean", "max"):
                row[method + "_" + label] = getattr(paired[method + "_objective"], label)()
            valid = samples.loc[samples[method + "_status"].eq("Valid")]
            # 成功率使用各算法自身有效组；其均值组集合可能不同，不替代配对均值。
            per_method.append(dict(m=int(m), method=method, Attempted_groups=len(samples),
                Valid_groups=len(valid), Success_rate=len(valid) / len(samples),
                Objective_mean=valid[method + "_objective"].mean(),
                Completion_time_mean=valid[method + "_completion_time"].mean(),
                Search_time_ms_mean=valid[method + "_time_ms"].mean(),
                Mean_scope="该方法自身有效组；方法间可能不是相同输入，比较使用配对统计文件"))
        objectives.append(row)
    return pd.DataFrame(objectives), pd.DataFrame(per_method)


# --- main ---
# 解析本入口的命令行参数、执行文件职责中的流程并保存/展示结果。
# 参数 argv：命令行参数序列；None 表示使用实际进程参数。
# 返回/副作用：进程退出码或检验结果；实际输出文件/副作用见文件头。
def main(argv=None):
    parser = argparse.ArgumentParser(description="论文图 8 的 S1234 算法比较实验。")
    parser.add_argument("--m-values", default=",".join(map(str, FIGURE8["m_values"])))
    parser.add_argument("--groups", type=int, default=FIGURE8["groups"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--profile", choices=("paper", "original"), default="paper")
    parser.add_argument("--pop-size", type=int, default=FIGURE8["pop_size"])
    parser.add_argument("--generations", type=int, default=FIGURE8["generations"])
    parser.add_argument("--methods", default=",".join(METHODS),
                        help="逗号分隔 Gurobi,NSGA2,Greedy,GA,PSO；始终保留 Gurobi 精度参照。")
    parser.add_argument("--input-run", help="复用旧实验的 instances 目录中的相同输入及 t，不重新生成。")
    ga_defaults, pso_defaults = ga_parameters(), pso_parameters()
    parser.add_argument("--ga-crossover-rate", type=float, default=ga_defaults["crossover_rate"])
    parser.add_argument("--ga-mutation-rate", type=float, default=ga_defaults["mutation_rate"])
    parser.add_argument("--ga-tournament-size", type=int, default=ga_defaults["tournament_size"])
    parser.add_argument("--ga-elite-count", type=int, default=ga_defaults["elite_count"])
    for key in ("inertia", "cognitive", "social", "velocity_limit"):
        parser.add_argument("--pso-" + key.replace("_", "-"), type=float, default=pso_defaults[key])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--no-latest", action="store_true", help="验证运行不覆盖正式实验的 latest 指针。")
    parser.add_argument("--output-dir")
    args = parser.parse_args(argv)
    try:
        sizes = [int(value) for value in args.m_values.split(",")]
    except ValueError:
        parser.error("m-values 必须是逗号分隔的整数。")
    if not sizes or len(set(sizes)) != len(sizes) or any(m < 8 or m > 30 for m in sizes) or args.groups < 1:
        parser.error("m 在 8—30 内且不重复，groups 至少为 1。")
    selected = args.methods.split(",")
    if len(set(selected)) != len(selected) or any(method not in METHODS for method in selected):
        parser.error("methods 必须是互不重复的 Gurobi,NSGA2,Greedy,GA,PSO 中的名称。")
    # 保留原方法顺序；新增算法采用局部 RNG，不改变后续输入的全局随机状态。
    # 原三方法保持先执行，GA/PSO追加；Gurobi始终作为精度分母保留。
    # 参照模型直接优化原质量目标；其余方法均收到同一 model_arguments。
    methods = tuple(method for method in METHODS if method == "Gurobi" or method in selected)
    if args.pop_size < 3 or args.generations < 0 or (args.seed is not None and args.seed < 0):
        parser.error("种群/粒子至少为 3、代数/迭代非负、种子非负。")
    ga_params = dict(pop_size=args.pop_size, generations=args.generations,
                    crossover_rate=args.ga_crossover_rate, mutation_rate=args.ga_mutation_rate,
                    tournament_size=args.ga_tournament_size, elite_count=args.ga_elite_count)
    pso_params = dict(swarm_size=args.pop_size, iterations=args.generations,
                     **{key: getattr(args, "pso_" + key) for key in
                        ("inertia", "cognitive", "social", "velocity_limit")})
    if (not 1 <= args.ga_tournament_size <= args.pop_size or not 0 <= args.ga_elite_count < args.pop_size
            or not all(np.isfinite(value) and 0 <= value <= 1 for value in
                       (args.ga_crossover_rate, args.ga_mutation_rate))
            or not all(np.isfinite(pso_params[key]) and pso_params[key] >= 0 for key in
                       ("inertia", "cognitive", "social"))
            or not np.isfinite(args.pso_velocity_limit) or args.pso_velocity_limit <= 0):
        parser.error("GA/PSO 参数超出有效范围。")
    replay = Path(args.input_run).expanduser().resolve() if args.input_run else None
    if replay:
        missing = [f"m{m}_group{group + 1}" for m in sizes for group in range(args.groups)
                   if not (replay / "instances" / f"m{m}_group{group + 1}" / "parameters.json").is_file()]
        if missing:
            parser.error("旧实验缺少请求的输入组，请调整 m-values/groups：" + ",".join(missing[:5]))
    seed_random(args.seed)
    output = run_directory("figure8", args.output_dir)
    parameters = nsga_parameters(args.profile)
    parameters.update(pop_size=args.pop_size, generations=args.generations)
    write_json(output / "run.json", dict(options=vars(args), scenario="figure8",
               methods=methods, nsga_parameters=parameters, ga_parameters=ga_params,
               pso_parameters=pso_params, solver="GUROBI", environment=environment_record(),
               new_parameter_source="heuristic_parameters.json；论文未规定 GA/PSO 参数。",
               nsga_parameter_source="nsga2_search_parameters.json；交叉率0.95、变异率0.1，与论文及用户最新要求一致。",
               input_policy="复用保存的输入及 t" if replay else "原输入分布；三种进化算法局部 RNG；同种子不保证与旧版输入相同，严格对比请复用 input-run",
               run_type="full_configuration" if sizes == FIGURE8["m_values"] and args.groups == 50
               and args.pop_size == 50 and args.generations == 100 else "limited_validation",
               numpy_initial_state=np.random.get_state(), python_initial_state=random.getstate(),
               sampling_policy="沿用原分布；失败样本保留输入并记录，不裁剪、不重采样。"))
    rows = []
    for m in sizes:
        for group in range(args.groups):
            path = output / "instances" / f"m{m}_group{group + 1}"
            row = dict(m=m, group=group + 1, t=np.nan)
            for method in methods:
                row.update({method + "_status": "NotRun", method + "_objective": np.nan,
                            method + "_time_ms": np.nan, method + "_completion_time": np.nan,
                            method + "_error": ""})
            search_seeds = {}
            for method, tag in (("NSGA2", 0), ("GA", 1), ("PSO", 2)):
                if method in methods:
                    # 独立 SeedSequence 产生可追踪局部种子，不推进 NumPy/Python 全局随机流。
                    search_seeds[method] = int(np.random.SeedSequence(
                        [args.seed, m, group + 1, tag] if args.seed is not None else None
                    ).generate_state(1)[0])
                    row[method + "_seed"] = search_seeds[method]
            try:
                source = replay / "instances" / f"m{m}_group{group + 1}" if replay else None
                # input-run 严格复用旧 Q1/Q2/L/La/P/q/循环次数/t，避免只凭种子假定输入相同。
                instance = load_instance(source) if source else random_instance(m, profile=args.profile)
                if source:
                    expected = {key: list(FIGURE8[key]) for key in
                                ("parallel_subtasks", "sequential_subtasks", "selective_subtasks", "loop_subtasks")}
                    if instance["Q1"].shape != (m, FIGURE8["n"]) or any(instance[key] != value for key, value in expected.items()):
                        raise ValueError("复用输入不是所选 m 的论文图 8 结构。")
                save_instance(path, instance)
                if not source:
                    # 新随机组只求一次质量基准以确定 t，五方法共同使用这个上限。
                    baseline = set_baseline_time(instance, msg=not args.quiet)
                    save_instance(path, instance)
                    np.savetxt(path / "baseline_T.csv", baseline, delimiter=",")
                else:
                    write_json(path / "input_source.json", dict(directory=source, time_limit="原 t 不变"))
                row["t"] = instance["t"]
            except (ValueError, RuntimeError, OSError, pulp.PulpSolverError) as error:
                for method in methods:
                    row[method + "_status"] = getattr(error, "status", "InvalidInput")
                    row[method + "_error"] = str(error)
            else:
                for method in methods:
                    problem = None
                    start = perf_counter()
                    try:
                        # 参照模型直接优化原质量目标；其余方法均收到同一 model_arguments。
                        if method == "Gurobi":
                            problem = GMRA(*model_arguments(instance))
                            T, value, completion, elapsed = problem.GMRA_solve(pulp.GUROBI(msg=not args.quiet))
                        elif method == "NSGA2":
                            problem = NSGA2(*model_arguments(instance), **parameters, seed=search_seeds[method])
                            _, value, elapsed = problem.run()
                            T = problem.best_solution
                            completion = total_time(T, instance)
                        elif method == "Greedy":
                            problem = Greedy(*model_arguments(instance))
                            T, value, elapsed = problem.solve()
                            completion = total_time(T, instance)
                        else:
                            implementation, options = (GA, ga_params) if method == "GA" else (PSO, pso_params)
                            problem = implementation(*model_arguments(instance), **options, seed=search_seeds[method])
                            T, value, elapsed = problem.run()
                            completion = total_time(T, instance)
                        issues = allocation_issues(T, instance["Q1"], instance["L"], instance["La"],
                                                   instance["q"], completion, instance["t"])
                        if issues or not np.isfinite(value):
                            raise ValueError("；".join(issues) or "目标值不是有限数值")
                        np.savetxt(path / (method + "_T.csv"), T, delimiter=",", fmt="%.10g")
                        row.update({method + "_status": "Valid", method + "_objective": value,
                                    method + "_time_ms": elapsed, method + "_completion_time": completion})
                    except (ValueError, RuntimeError, pulp.PulpSolverError) as error:
                        row[method + "_status"] = getattr(error, "status", "SearchFailed")
                        row[method + "_error"] = str(error)
                        # 失败耗时也记录；无效质量不得当作 0 进入配对精度。
                        row[method + "_time_ms"] = (perf_counter() - start) * 1000
                        candidate = getattr(problem, "assignment", None)
                        if candidate is not None:
                            np.savetxt(path / (method + "_failed_T.csv"), candidate, delimiter=",")
                    if method in ("NSGA2", "GA", "PSO") and problem is not None:
                        write_json(path / (method + "_search.json"), problem.search_record())
            rows.append(row)
            write_json(path / "result.json", row)
            # 每组完成立即刷新累计 CSV，文件存在并不代表600组已经结束。
            pd.DataFrame(rows).to_csv(output / "raw_results.csv", index=False)
            times, precision = statistics(rows, methods)
            times.to_csv(output / "Solution_time_S1234.csv", index=False)
            precision.to_csv(output / "Precise_S1234.csv", index=False)
            objectives, per_method = additional_statistics(rows, methods)
            objectives.to_csv(output / "Objective_S1234.csv", index=False)
            per_method.to_csv(output / "Success_S1234.csv", index=False)
            print(f"m={m}, group={group + 1}: " + ", ".join(method + "=" + row[method + "_status"] for method in methods))
    plot_results(times, precision, output / "Figure9_comparison.png", show=not args.no_show, methods=methods)
    if not args.no_latest:
        write_json(OUTPUT_DIR / "figure8" / "latest.json", dict(directory=output))
    print("图 8 的逐组输入、失败原因、有效样本数和统计结果保存至：", output)
    return 0


# 直接运行入口：仅在作为脚本执行时触发；被其他模块导入不会自动跑实验。
# 入口行为：默认 m=8,10,...,30，每档 50 组；可复用旧 input-run 和指定方法。；逐组原始 CSV、质量/时间/精度统计、成功率、矩阵、参数与比较 PNG。
if __name__ == "__main__":
    raise SystemExit(main())
