# ================ 详细中文说明（2026-11-20，仅注释） ================
# 文件：ECARGO/heuristic_runner.py
# 职责：GA/PSO 独立命令行运行器，支持直接复用一组已保存输入。
# 输入：method=GA/PSO，命令行选项；instance-dir 可读取原 Q1/Q2 与全部参数。
# 输出：outputs/heuristics/<方法>/<时间戳> 下的输入、T、run/result.json、历史。
# 求解器：复用输入全过程无需求解器；生成新随机输入时按原实验用 Gurobi 求基准 t。
# 随机与场景：输入种子和搜索种子记录；profile 不覆盖 instance-dir 中已保存的数值。
# 说明：本轮只更正/增加#注释；完整目录、接口和运行命令见项目文件完整说明.md。
"""在同一份已保存输入上单独运行 GA/PSO；生成新图 8 输入时沿用 Gurobi 基准 t。"""
import argparse
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform

import numpy as np

from ECARGO.runtime import SearchFailure, run_directory, save_instance, write_json
from ECARGO.scenarios import FIGURE8, model_arguments, random_instance, seed_random, set_baseline_time, validate_scenario
from ECARGO.solvers.heuristics.common import ga_parameters, pso_parameters


# --- heuristic_environment ---
# 记录 Python/NumPy 及可选求解器包版本，缺包记为 null 而不是强制导入。
# 返回/副作用：环境版本字典，缺少可选包记为 None。
def heuristic_environment():
    packages = {}
    for name in ("numpy", "pulp", "gurobipy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(python=platform.python_version(), platform=platform.platform(), packages=packages)


# --- load_instance ---
# 按绝对目录读取 Q1.npy、Q2.npy、parameters.json，保留原数据和时间上限。
# 参数 directory：输入单组目录，内含两个 NPY 和参数 JSON。
# 返回/副作用：完整的原 instance 字典，原 t 保留。
def load_instance(directory):
    directory = Path(directory).expanduser().resolve()
    instance = json.loads((directory / "parameters.json").read_text(encoding="utf-8"))
    instance["Q1"] = np.load(directory / "Q1.npy", allow_pickle=False)
    instance["Q2"] = np.load(directory / "Q2.npy", allow_pickle=False)
    validate_scenario(instance)
    if instance["t"] is None:
        raise ValueError("保存的输入没有时间上限 t；应选择完成基准求解的实例目录。")
    return instance


# --- main ---
# 解析本入口的命令行参数、执行文件职责中的流程并保存/展示结果。
# 参数 method：独立运行 GA 或 PSO 的标识。
# 参数 argv：命令行参数序列；None 表示使用实际进程参数。
# 返回/副作用：进程退出码或检验结果；实际输出文件/副作用见文件头。
def main(method, argv=None):
    parser = argparse.ArgumentParser(description=f"{method} 求解图 8 S1234；--instance-dir 复用原输入，无需求解器。")
    parser.add_argument("--instance-dir", help="含 Q1.npy、Q2.npy、parameters.json 的单组目录。")
    parser.add_argument("--m", type=int, default=8)
    parser.add_argument("--seed", type=int, help="输入和搜索的随机种子；未指定时保持随机运行。")
    parser.add_argument("--profile", choices=("paper", "original"), default="paper")
    parser.add_argument("--pop-size", type=int, default=50, help="GA 种群 / PSO 粒子数。")
    parser.add_argument("--generations", type=int, default=100, help="GA 代数 / PSO 迭代数。")
    if method == "GA":
        defaults = ga_parameters()
        parser.add_argument("--crossover-rate", type=float, default=defaults["crossover_rate"])
        parser.add_argument("--mutation-rate", type=float, default=defaults["mutation_rate"])
        parser.add_argument("--tournament-size", type=int, default=defaults["tournament_size"])
        parser.add_argument("--elite-count", type=int, default=defaults["elite_count"])
    else:
        defaults = pso_parameters()
        for key in ("inertia", "cognitive", "social", "velocity_limit"):
            parser.add_argument("--" + key.replace("_", "-"), type=float, default=defaults[key])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--output-dir")
    args = parser.parse_args(argv)
    if not 8 <= args.m <= 30 or args.pop_size < 3 or args.generations < 0:
        parser.error("m 在 [8,30] 内；种群/粒子至少 3、代数/迭代非负。")
    if args.seed is not None and args.seed < 0:
        parser.error("seed 必须非负。")
    seed_random(args.seed)
    # 读取原组时不重新抽样、不重新求基准t；生成新组才调用Gurobi基准。
    instance = load_instance(args.instance_dir) if args.instance_dir else random_instance(args.m, profile=args.profile)
    # 这是输入准备阶段的Gurobi调用，独立GA/PSO核心搜索仍不使用求解器。
    if not args.instance_dir:
        set_baseline_time(instance, msg=not args.quiet)
    output = run_directory("heuristics/" + method, args.output_dir)
    save_instance(output, instance)
    if method == "GA":
        from ECARGO.solvers.heuristics.ga import GA
        parameters = dict(pop_size=args.pop_size, generations=args.generations,
                          **{key: getattr(args, key) for key in
                             ("crossover_rate", "mutation_rate", "tournament_size", "elite_count")})
        implementation = GA
    else:
        from ECARGO.solvers.heuristics.pso import PSO
        parameters = dict(swarm_size=args.pop_size, iterations=args.generations,
                          **{key: getattr(args, key) for key in
                             ("inertia", "cognitive", "social", "velocity_limit")})
        implementation = PSO
    write_json(output / "run.json", dict(method=method, options=vars(args), parameters=parameters,
               parameter_source="新增算法参数，非论文给定", environment=heuristic_environment(),
               baseline_policy="复用保存的 t" if args.instance_dir else "原 GMRA_q + GUROBI 基准 t"))
    problem = implementation(*model_arguments(instance), **parameters, seed=args.seed)
    try:
        T, value, elapsed = problem.run()
    except SearchFailure as error:
        np.savetxt(output / "failed_T.csv", problem.assignment, delimiter=",", fmt="%d")
        write_json(output / "result.json", dict(status="SearchFailed", error=str(error), **problem.search_record()))
        print(str(error))
        print("失败记录与原输入保存至：", output)
        return 2
    np.savetxt(output / "T.csv", T, delimiter=",", fmt="%d")
    write_json(output / "result.json", dict(status="Valid", objective=value,
               completion_time=problem.completion_time, **problem.search_record()))
    print("分配矩阵 T：\n", T)
    print(f"{method}: 质量目标={value:.10g}, 完成时间={problem.completion_time:.10g}, 求解时间={elapsed:.3f} ms")
    print("结果、输入、参数与收敛记录保存至：", output)
    return 0
