# ================ 详细中文说明（2026-11-20，仅注释） ================
# 文件：ECARGO/s1234_runner.py
# 职责：通用 S1234 的命令行入口，默认分别求解图 7 和图 8。
# 输入：scenario、profile、m、seed；固定/随机/legacy 场景由 scenarios 产生。
# 输出：outputs/s1234/<时间戳>/<场景> 内分别保存输入、分配及状态。
# 求解器：显式 Gurobi；图 8 先求原无时间约束基准，其他场景直接求解。
# 随机与场景：成功退出码 0，任一场景失败则非零；两个场景不会复用错误输入。
# 说明：本轮只更正/增加#注释；完整目录、接口和运行命令见项目文件完整说明.md。
"""S1234 的图 7、图 8 入口与可追溯输出；原 30×30 演示可通过 legacy 调用。"""
import argparse
import random

import numpy as np
import pulp

from ECARGO.solvers.exact.s1234 import GMRA
from ECARGO.runtime import run_directory, save_instance, write_json, environment_record
from ECARGO.scenarios import figure7, random_instance, legacy_scenario, seed_random, set_baseline_time, model_arguments


# --- main ---
# 解析本入口的命令行参数、执行文件职责中的流程并保存/展示结果。
# 参数 argv：命令行参数序列；None 表示使用实际进程参数。
# 返回/副作用：进程退出码或检验结果；实际输出文件/副作用见文件头。
def main(argv=None):
    parser = argparse.ArgumentParser(description="分别求解论文图 7 和图 8 的 S1234 问题。")
    parser.add_argument("--scenario", choices=("both", "figure7", "figure8", "legacy"), default="both")
    parser.add_argument("--profile", choices=("paper", "original"), default="paper")
    parser.add_argument("--m", type=int, default=8, help="图 8 单实例的服务数（8—30）。")
    parser.add_argument("--seed", type=int, help="可选随机种子；实际输入和随机状态会保存。")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--output-dir")
    args = parser.parse_args(argv)
    if not 8 <= args.m <= 30:
        parser.error("图 8 的 m 应在 8—30 之间。")
    seed_random(args.seed)
    random_state = dict(numpy=np.random.get_state(), python=random.getstate())
    root = run_directory("s1234", args.output_dir)
    # both明确展开为两个独立场景，不能把30×30图7误当10任务图8。
    scenarios = ("figure7", "figure8") if args.scenario == "both" else (args.scenario,)
    records = []
    for scenario in scenarios:
        path = root / scenario
        try:
            instance = (figure7(args.profile) if scenario == "figure7" else
                        legacy_scenario() if scenario == "legacy" else
                        random_instance(args.m, profile=args.profile))
            save_instance(path, instance)
            if scenario == "figure8":
                baseline = set_baseline_time(instance, msg=not args.quiet)
                np.savetxt(path / "baseline_T.csv", baseline, delimiter=",")
                save_instance(path, instance)
            T, value, completion, elapsed = GMRA(*model_arguments(instance)).GMRA_solve(
                pulp.GUROBI(msg=not args.quiet))
            np.savetxt(path / "T.csv", T, delimiter=",", fmt="%.10g")
            # 完成时间与搜索毫秒分别记录，不能混成同一时间指标。
            record = dict(scenario=scenario, status="Optimal", objective=value,
                          completion_time=completion, solution_time_ms=elapsed, solver="GUROBI")
            print(f"{scenario}: objective={value:.6f}, completion={completion:.6f}, time={elapsed} ms")
        except (RuntimeError, ValueError, pulp.PulpSolverError) as error:
            record = dict(scenario=scenario, status=getattr(error, "status", "Failed"), error=str(error))
            print(f"{scenario}: {record['status']}，{error}")
        write_json(path / "result.json", record)
        records.append(record)
    write_json(root / "run.json", dict(options=vars(args), initial_random_state=random_state,
                                      environment=environment_record(), results=records))
    print("两个问题的输入、分配和结果分别保存至：", root)
    return int(any(record["status"] != "Optimal" for record in records))


# 直接运行入口：仅在作为脚本执行时触发；被其他模块导入不会自动跑实验。
# 入口行为：scenario、profile、m、seed；固定/随机/legacy 场景由 scenarios 产生。；outputs/s1234/<时间戳>/<场景> 内分别保存输入、分配及状态。
if __name__ == "__main__":
    raise SystemExit(main())
