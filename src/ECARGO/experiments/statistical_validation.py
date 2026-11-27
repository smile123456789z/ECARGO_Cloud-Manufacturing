# ================ 详细中文说明（2026-11-20，仅注释） ================
# 文件：ECARGO/experiments/GMRATC_statistical_validation.py
# 职责：表 16 的 S1/S2/S3/S4/S1234 配对统计检验。
# 输入：默认 m=8,n=10、50 组、tight-factor=0.9、对照 t=10000000。
# 输出：raw_results.csv、Table16_recomputed.csv、每组有/无紧约束分配及实际输入。
# 求解器：全部模型由 Gurobi 求解；只对有效配对质量做 t 检验和方差比。
# 随机与场景：随机输入会变化；零方差/样本不足显式记录，F 的 p>0.05 不等于证明稳定。
# 说明：本轮只更正/增加#注释；完整目录、接口和运行命令见项目文件完整说明.md。
"""论文表 16：沿用原配对 t 检验与方差比计算，记录五种模型的有效样本。"""

import argparse
import random
import numpy as np
import pandas as pd
import pulp
from scipy.stats import ttest_rel, f

from ECARGO.solvers.exact.gmra_quality import GMRA as BaseGMRA
from ECARGO.solvers.exact import s1, s2, s3, s4, s1234
from ECARGO.runtime import validate_inputs, run_directory, save_instance, write_json, environment_record
from ECARGO.scenarios import random_instance, seed_random, total_time, model_arguments

CASES = ("S1", "S2", "S3", "S4", "S1234")


# --- case_instance ---
# 从同一随机输入派生指定纯结构或四结构实例，按结构对齐概率和任务集合。
# 参数 instance：统一模型输入字典；包含 Q1/Q2/L/La/t/q/P/结构/循环次数。
# 参数 case：S1/S2/S3/S4/S1234 的结构标识。
# 返回/副作用：新的浅拷贝 instance，原矩阵数据共享但不改写。
def case_instance(instance, case):
    result = dict(instance)
    n = instance["Q1"].shape[1]
    groups = {key: [] for key in ("parallel_subtasks", "sequential_subtasks", "selective_subtasks", "loop_subtasks")}
    if case == "S1234":
        groups = {key: list(instance[key]) for key in groups}
        # 原统计脚本生成 10 个概率；混合模型只使用 ST5、ST6，按对应分量归一化。
        # 原统计输入有10个概率，四结构只取ST5/ST6分量并重新归一化。
        P = instance["P"][groups["selective_subtasks"]]
        result["P"] = P / P.sum()
    else:
        key = ("parallel_subtasks", "sequential_subtasks", "selective_subtasks", "loop_subtasks")[CASES.index(case)]
        groups[key] = list(range(n))
        result["P"] = instance["P"] if case == "S3" else []
    result.update(groups, scenario=case)
    return result


# --- solve ---
# 完成本文件规定的求解/构造过程；读取其返回接口和状态后再统计。
# 参数 instance：统一模型输入字典；包含 Q1/Q2/L/La/t/q/P/结构/循环次数。
# 参数 case：S1/S2/S3/S4/S1234 的结构标识。
# 参数 t：任务完成时间上限，单位与时间矩阵相同。
# 参数 quiet：是否抑制求解日志。
# 返回/副作用：本函数职责中说明的结果或对象状态。
def solve(instance, case, t, quiet):
    solver = pulp.GUROBI(msg=not quiet)
    Q1, Q2, L, La, q = (instance[key] for key in ("Q1", "Q2", "L", "La", "q"))
    if case == "S1":
        return s1.GMRA(Q1, Q2, L, La, t, q).GMRA_solve(solver)
    if case == "S2":
        return s2.GMRA(Q1, Q2, L, La, t, q).GMRA_solve(solver)
    if case == "S3":
        return s3.GMRA(Q1, Q2, L, La, t, instance["P"], q).GMRA_solve(solver)
    if case == "S4":
        return s4.GMRA(Q1, Q2, L, La, t, instance["cycle_time"], q).GMRA_solve(solver)
    data = dict(instance, t=t)
    T, value, _, ms = s1234.GMRA(*model_arguments(data)).GMRA_solve(solver)
    return T, value, ms / 1000


# --- summarize ---
# 对有效配对质量做 t 检验和方差比；零方差或样本不足不伪造有效 p 值。
# 参数 rows：已运行组的结果记录字典列表。
# 返回/副作用：每种结构一行的统计 DataFrame。
def summarize(rows):
    frame = pd.DataFrame(rows)
    summaries = []
    for case, samples in frame.groupby("case", sort=False):
        valid = samples.loc[samples["status"].eq("Valid")]
        record = dict(case=case, attempted=len(samples), valid_pairs=len(valid), t_pvalue=np.nan,
                      F_pvalue=np.nan, F=np.nan, note="")
        if len(valid) >= 2:
            a = valid["with_t"].to_numpy(dtype=float)
            b = valid["without_t"].to_numpy(dtype=float)
            # 配对检验比较同一组有紧时间约束和宽松对照的质量值。
            record["t_pvalue"] = float(ttest_rel(a, b).pvalue)
            va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
            if vb > 0 and va > 0:
                ratio = va / vb
                record["F"] = ratio
                # 方差比双侧p值沿用原公式，配对数据的分布假设需另外审查。
                record["F_pvalue"] = float(2 * min(f.cdf(ratio, len(a)-1, len(a)-1),
                                                  f.sf(ratio, len(a)-1, len(a)-1)))
            else:
                record["note"] = "零方差；不将退化的 F 检验写成有效 p 值。"
        else:
            record["note"] = "有效配对样本不足 2。"
        summaries.append(record)
    return pd.DataFrame(summaries)


# --- main ---
# 解析本入口的命令行参数、执行文件职责中的流程并保存/展示结果。
# 参数 argv：命令行参数序列；None 表示使用实际进程参数。
# 返回/副作用：进程退出码或检验结果；实际输出文件/副作用见文件头。
def main(argv=None):
    parser = argparse.ArgumentParser(description="论文表 16 的五种结构；--cases S4 可保留原单结构实验。")
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--groups", type=int, default=50)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--tight-factor", type=float, default=0.9)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--output-dir")
    args = parser.parse_args(argv)
    cases = args.cases.split(",")
    if any(case not in CASES for case in cases) or len(set(cases)) != len(cases) or args.groups < 1 or args.tight_factor <= 0:
        parser.error("cases 不重复且属于 S1/S2/S3/S4/S1234，groups 和 tight-factor 必须为正。")
    seed_random(args.seed)
    output = run_directory("statistical_validation", args.output_dir)
    write_json(output / "run.json", dict(options=vars(args), solver="GUROBI", m=8, n=10,
               control_t=10000000, environment=environment_record(),
               numpy_initial_state=np.random.get_state(),
               python_initial_state=random.getstate(),
               method_note="保留原 t/F 计算方法；F 的配对样本分布假设需另外审查，p>0.05 不能证明稳定。"))
    rows = []
    for group in range(args.groups):
        path = output / "instances" / f"group{group + 1}"
        try:
            instance = random_instance(8, profile="original", probability_count=10)
            save_instance(path, instance)
            validate_inputs(instance["Q1"], instance["L"], instance["La"], instance["q"], Q2=instance["Q2"])
            baseline, _, _ = BaseGMRA(instance["Q1"], instance["L"], instance["La"], instance["q"]).GMRA_solve(
                pulp.GUROBI(msg=not args.quiet))
            np.savetxt(path / "baseline_T.csv", baseline, delimiter=",")
            baseline_error = None
        except (ValueError, RuntimeError, pulp.PulpSolverError) as error:
            baseline_error = error
        for case in cases:
            row = dict(group=group + 1, case=case, status="Valid", t=np.nan,
                       with_t=np.nan, without_t=np.nan, error="")
            try:
                if baseline_error is not None:
                    raise baseline_error
                data = case_instance(instance, case)
                # 紧上限=原无时间约束分配的结构时间×tight-factor，默认0.9。
                t = total_time(baseline, data) * args.tight_factor
                row["t"] = t
                save_instance(path / case, dict(data, t=t))
                T1, value1, _ = solve(data, case, t, args.quiet)
                T2, value2, _ = solve(data, case, 10000000, args.quiet)
                row.update(with_t=value1, without_t=value2)
                np.savetxt(path / case / "with_t_T.csv", T1, delimiter=",")
                np.savetxt(path / case / "without_t_T.csv", T2, delimiter=",")
            except (ValueError, RuntimeError, pulp.PulpSolverError) as error:
                row.update(status=getattr(error, "status", "Failed"), error=str(error))
            rows.append(row)
            print(f"group={group + 1}, {case}: {row['status']}")
        pd.DataFrame(rows).to_csv(output / "raw_results.csv", index=False)
        summarize(rows).to_csv(output / "Table16_recomputed.csv", index=False)
    print(summarize(rows).to_string(index=False))
    print("配对样本、实际输入、失败原因与重算表 16 保存至：", output)
    return 0


# 直接运行入口：仅在作为脚本执行时触发；被其他模块导入不会自动跑实验。
# 入口行为：默认 m=8,n=10、50 组、tight-factor=0.9、对照 t=10000000。；raw_results.csv、Table16_recomputed.csv、每组有/无紧约束分配及实际输入。
if __name__ == "__main__":
    raise SystemExit(main())
