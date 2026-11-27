# ================ 详细中文说明（2026-11-20，仅注释） ================
# 文件：ECARGO/experiments/GMRATC_TimeConstraint_Experiment.py
# 职责：S1234 时间上限敏感性实验，默认图 7；只改变 t，保持其他输入固定。
# 输入：默认 t=2000..3000、步长 50；exclude-stop 可恢复原 2950 终点。
# 输出：每个 t 的矩阵、time_constraint_results.csv、差分斜率和双面板图。
# 求解器：每个时间点显式 Gurobi；不可行点保留状态及 NaN，不改输入。
# 随机与场景：默认图 7 固定；figure8 时输入随机但只生成一次，整个扫描共享。
# 说明：本轮只更正/增加#注释；完整目录、接口和运行命令见项目文件完整说明.md。
"""S1234 时间上限实验：显式选择图 7、图 8 或原 30×30 演示。"""

import argparse
import random
import numpy as np
import pandas as pd
import pulp

from ECARGO.solvers.exact.s1234 import GMRA
from ECARGO.runtime import run_directory, save_instance, write_json, environment_record
from ECARGO.scenarios import figure7, random_instance, legacy_scenario, seed_random, set_baseline_time, model_arguments


# --- main ---
# 解析本入口的命令行参数、执行文件职责中的流程并保存/展示结果。
# 参数 argv：命令行参数序列；None 表示使用实际进程参数。
# 返回/副作用：进程退出码或检验结果；实际输出文件/副作用见文件头。
def main(argv=None):
    parser = argparse.ArgumentParser(description="时间敏感性实验；只改变 t，两个问题的输入不混用。")
    parser.add_argument("--scenario", choices=("figure7", "figure8", "legacy"), default="figure7")
    parser.add_argument("--profile", choices=("paper", "original"), default="paper")
    parser.add_argument("--m", type=int, default=8)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--t-start", type=int, default=2000)
    parser.add_argument("--t-stop", type=int, default=3000)
    parser.add_argument("--step", type=int, default=50)
    parser.add_argument("--exclude-stop", action="store_true", help="保留原 range 的 2950 终点；默认按论文包括 3000。")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--output-dir")
    args = parser.parse_args(argv)
    if args.step <= 0 or args.t_start > args.t_stop or not 8 <= args.m <= 30:
        parser.error("step 为正，t-start 不大于 t-stop，m 在 8—30。")
    seed_random(args.seed)
    random_state = dict(numpy=np.random.get_state(), python=random.getstate())
    output = run_directory("time_constraint/" + args.scenario, args.output_dir)
    instance = (figure7(args.profile) if args.scenario == "figure7" else
                legacy_scenario() if args.scenario == "legacy" else random_instance(args.m, profile=args.profile))
    save_instance(output / "input", instance)
    if args.scenario == "figure8":
        set_baseline_time(instance, msg=not args.quiet)
        save_instance(output / "input", instance)
    write_json(output / "run.json", dict(options=vars(args), initial_random_state=random_state,
                                        solver="GUROBI", environment=environment_record()))
    # 默认包含3000；exclude-stop保持原range不包含上界的行为。
    stop = args.t_stop if args.exclude_stop else args.t_stop + 1
    rows = []
    # 每轮仅用新的t构造字典，质量、耗时、容量、需求和结构保持不变。
    for t in range(args.t_start, stop, args.step):
        try:
            T, value, completion, ms = GMRA(*model_arguments(dict(instance, t=t))).GMRA_solve(
                pulp.GUROBI(msg=not args.quiet))
            np.savetxt(output / f"T_t{t}.csv", T, delimiter=",", fmt="%.10g")
            row = dict(t=t, ObjV=value, completion_time=completion, solution_time_ms=ms, status="Optimal", error="")
        except (ValueError, RuntimeError, pulp.PulpSolverError) as error:
            row = dict(t=t, ObjV=np.nan, completion_time=np.nan, solution_time_ms=np.nan,
                       status=getattr(error, "status", "Failed"), error=str(error))
        rows.append(row)
        df = pd.DataFrame(rows)
        # 相邻点质量差/阈值差是离散差分，第一项正常为NaN，不是解析导数。
        df["derivative"] = df["ObjV"].diff() / df["t"].diff()
        df.to_csv(output / "time_constraint_results.csv", index=False)
        print(f"t={t}: {row['status']}, objective={row['ObjV']}")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].plot(df["t"], df["ObjV"], marker="o", linewidth=2)
    axes[1].plot(df["t"], df["derivative"], marker="o", linewidth=2)
    axes[0].set(xlabel="t", ylabel="Objective Value")
    axes[1].set(xlabel="t", ylabel="Derivative")
    fig.tight_layout()
    fig.savefig(output / "S1234_Time_Constraint_Experiment.png", dpi=200)
    if not args.no_show:
        plt.show()
    plt.close(fig)
    print("输入、各时间点的状态、分配和图像保存至：", output)
    return 0


# 直接运行入口：仅在作为脚本执行时触发；被其他模块导入不会自动跑实验。
# 入口行为：默认 t=2000..3000、步长 50；exclude-stop 可恢复原 2950 终点。；每个 t 的矩阵、time_constraint_results.csv、差分斜率和双面板图。
if __name__ == "__main__":
    raise SystemExit(main())
