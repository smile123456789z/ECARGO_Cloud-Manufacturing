# ================ 详细中文说明（2026-11-20，仅注释） ================
# 文件：ECARGO/plot_graph.py
# 职责：读取图 8 已保存的质量精度与耗时统计，兼容三方法或五方法输出。
# 输入：input-dir 或 outputs/figure8/latest.json 指向的统计目录。
# 输出：同目录 Figure9_comparison.png，并打印相对 Gurobi 的均值差。
# 求解器：无需求解器；这里只读 CSV 作图，不生成新算法结果。
# 随机与场景：已有数据相同则曲线相同；默认 plt.show 会等待用户关闭窗口。
# 说明：本轮只更正/增加#注释；完整目录、接口和运行命令见项目文件完整说明.md。
"""读取图 8 的真实统计结果绘图；从 m 列对齐规模，不使用写死的横坐标。"""
from pathlib import Path

import argparse
import json
import pandas as pd

from ECARGO.runtime import OUTPUT_DIR, PROJECT_DIR
from ECARGO.experiments.compare_algorithms import METHODS, plot_results


# --- main ---
# 解析本入口的命令行参数、执行文件职责中的流程并保存/展示结果。
# 参数 argv：命令行参数序列；None 表示使用实际进程参数。
# 返回/副作用：进程退出码或检验结果；实际输出文件/副作用见文件头。
def main(argv=None):
    parser = argparse.ArgumentParser(description="绘制图 8 算法比较实验的统计结果。")
    parser.add_argument("--input-dir", help="包含两个统计 CSV 的实验输出目录。")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args(argv)
    if args.input_dir:
        path = Path(args.input_dir).expanduser().resolve()
    else:
        pointer = OUTPUT_DIR / "figure8" / "latest.json"
        path = Path(json.loads(pointer.read_text(encoding="utf-8"))["directory"]) if pointer.exists() else PROJECT_DIR
    filenames = ("Solution_time_S1234.csv", "Precise_S1234.csv")
    missing = [name for name in filenames if not (path / name).exists()]
    if missing:
        parser.error("缺少图 8 实验结果：" + "、".join(missing)
                     + "。请先运行 python -m ECARGO.experiments.compare_algorithms，或指定 --input-dir。")
    frames = [pd.read_csv(path / name) for name in filenames]
    methods = [method for method in METHODS if method + "_mean" in frames[0].columns
               and method + "_mean" in frames[1].columns]
    columns = ["m"] + [method + "_mean" for method in methods]
    for frame in frames:
        if "Gurobi" not in methods or not set(columns).issubset(frame.columns) or frame["m"].duplicated().any():
            parser.error("CSV 必须包含唯一的 m 列及 Gurobi 和所比较方法的 mean 列。")
    if set(frames[0]["m"]) != set(frames[1]["m"]):
        parser.error("两个统计 CSV 的 m 集合不一致，不能对齐绘图。")
    times, precision = (frame.sort_values("m").reset_index(drop=True) for frame in frames)
    for method in (method for method in methods if method != "Gurobi"):
        time_difference = (times[method + "_mean"] - times["Gurobi_mean"]).mean()
        precision_difference = (precision["Gurobi_mean"] - precision[method + "_mean"]).mean()
        print(f"Gurobi vs {method}: 平均时间差={time_difference} ms，平均精度差={precision_difference}")
    plot_results(times, precision, path / "Figure9_comparison.png", show=not args.no_show)
    print("图像保存至：", path / "Figure9_comparison.png")
    return 0


# 直接运行入口：仅在作为脚本执行时触发；被其他模块导入不会自动跑实验。
# 入口行为：input-dir 或 outputs/figure8/latest.json 指向的统计目录。；同目录 Figure9_comparison.png，并打印相对 Gurobi 的均值差。
if __name__ == "__main__":
    raise SystemExit(main())
