# ================ 详细中文说明（2026-11-20，仅注释） ================
# 文件：ECARGO/runtime.py
# 职责：公共路径、输入/输出合法性校验、错误类型和可追溯保存工具。
# 输入：质量/时间矩阵、容量与需求、分配矩阵、运行目录及结果字典。
# 输出：合法性结果、路径和 JSON/NPY/CSV 文件；自身无算法实验 main。
# 求解器：本文件不求解；extract_assignment 接收已经求解的 PuLP 模型。
# 随机与场景：目录时间戳使用 UTC；任务完成时间单位由 Q2 决定，求解时间另行记录。
# 说明：本轮只更正/增加#注释；完整目录、接口和运行命令见项目文件完整说明.md。
"""路径、结果校验与实验记录；不增加或改写优化目标和模型约束。"""
from datetime import datetime, timezone
from pathlib import Path
import json
import platform

import numpy as np

PACKAGE_DIR = Path(__file__).resolve().parent
RESOURCE_DIR = PACKAGE_DIR / "resources"
DATA_DIR = RESOURCE_DIR / "benchmark"
CONFIG_DIR = RESOURCE_DIR / "config"

# Use the checkout for source runs, and the caller's directory for installed wheels.
_source_root = PACKAGE_DIR.parent.parent
PROJECT_DIR = (_source_root if PACKAGE_DIR.parent.name == "src"
               and (_source_root / "pyproject.toml").is_file() else Path.cwd())
OUTPUT_DIR = PROJECT_DIR / "outputs"


# 类 SolverResultError：错误/控制状态类型，不是优化模型或实验入口。
class SolverResultError(RuntimeError):
    # --- SolverResultError.__init__ ---
    # 保存构造参数并建立本对象需要的状态；构造本身不等于完成一次求解。
    # 参数 status：求解器/检查状态字符串。
    # 返回/副作用：不返回计算解；状态保存在对象属性。
    def __init__(self, status):
        self.status = status
        super().__init__(f"求解器未返回最优解，状态为 {status}；该结果不进入统计。")


# 类 SearchFailure：错误/控制状态类型，不是优化模型或实验入口。
class SearchFailure(RuntimeError):
    """启发式未找到可行解；不代表整数规划模型必然无解。"""


# --- validate_inputs ---
# 只校验矩阵、整数需求/容量、时间、概率及任务分组，不改写输入。
# 参数 Q：m×n 质量矩阵，行=服务、列=任务。
# 参数 L：n 项整数任务需求，约束 T 的列和。
# 参数 La：m 项整数服务容量，限制 T 的行和。
# 参数 q：最低质量门槛；现有模型允许 Q=q。
# 参数 Q2：m×n 单位资源耗时矩阵，要求正且有限。
# 参数 t：任务完成时间上限，单位与时间矩阵相同。
# 参数 P：与选择任务列表顺序对应的概率向量。
# 参数 structures：四个互斥且覆盖全部任务的索引列表。
# 返回/副作用：None；不合法时 ValueError。
def validate_inputs(Q, L, La, q, Q2=None, t=None, P=None, structures=None):
    Q = np.asarray(Q)
    if Q.ndim != 2 or 0 in Q.shape or not np.isfinite(Q).all():
        raise ValueError("质量矩阵必须是非空且数值有限的二维矩阵。")
    m, n = Q.shape
    for name, values, size in (("L", L, n), ("La", La, m)):
        values = np.asarray(values)
        if values.shape != (size,) or not np.isfinite(values).all():
            raise ValueError(f"{name} 长度或数值不正确。")
        if np.any(values < 0) or np.any(values != np.floor(values)):
            raise ValueError(f"{name} 必须包含非负整数。")
    if not np.isfinite(q):
        raise ValueError("资质门槛必须是有限数值。")
    if Q2 is not None:
        Q2 = np.asarray(Q2)
        if Q2.shape != Q.shape or not np.isfinite(Q2).all() or np.any(Q2 <= 0):
            raise ValueError("时间矩阵必须与质量矩阵同形，且全部为正的有限数值；不会自动改写数据。")
    if t is not None and (not np.isfinite(t) or t < 0):
        raise ValueError("时间上限必须是非负有限数值。")
    if structures is not None:
        indices = [j for group in structures for j in group]
        if any(not isinstance(j, (int, np.integer)) for j in indices):
            raise ValueError("任务索引必须为整数。")
        if sorted(indices) != list(range(n)):
            raise ValueError("任务集合必须互不重叠，并恰好覆盖全部任务（索引从 0 开始）。")
        if P is not None:
            P = np.asarray(P)
            if P.shape != (len(structures[2]),) or not np.isfinite(P).all() or np.any(P < 0):
                raise ValueError("选择概率长度必须与选择任务数一致，且为非负有限数值。")
            if len(P) and not np.isclose(P.sum(), 1):
                raise ValueError("选择概率之和必须为 1。")


# --- extract_assignment ---
# 要求 PuLP 最优状态和有效变量，用数字 i/j 索引取值，避免字符串排序错位。
# 参数 problem：待求解的模型/GMRA 对象，依所在函数而定。
# 参数 variables：以数值 (i,j) 索引访问的 PuLP 决策变量字典。
# 参数 m：服务行数；图8限制在8—30。
# 参数 n：任务列数。
# 返回/副作用：m×n 浮点表示的整数决策矩阵；异常时 SolverResultError。
def extract_assignment(problem, variables, m, n):
    import pulp
    if problem.status != pulp.LpStatusOptimal:
        raise SolverResultError(pulp.LpStatus[problem.status])
    values = [[pulp.value(variables[i, j]) for j in range(n)] for i in range(m)]
    if any(value is None for row in values for value in row):
        raise SolverResultError("MissingDecisionValue")
    # 按 (i,j) 数字位置构建矩阵；不能按变量名称字典序直接重排。
    T = np.asarray(values, dtype=float)
    if not np.isfinite(T).all() or not problem.valid(eps=1e-5):
        raise SolverResultError("InvalidDecisionValues")
    return T


# --- allocation_issues ---
# 返回分配矩阵违反原约束的原因列表；空列表表示通过这些数值容差检查。
# 参数 T：m×n 资源分配矩阵，元素表示原子工作量数量。
# 参数 Q：m×n 质量矩阵，行=服务、列=任务。
# 参数 L：n 项整数任务需求，约束 T 的列和。
# 参数 La：m 项整数服务容量，限制 T 的行和。
# 参数 q：最低质量门槛；现有模型允许 Q=q。
# 参数 completion_time：由分配计算的任务完成时间，不是算法运行耗时。
# 参数 t：任务完成时间上限，单位与时间矩阵相同。
# 返回/副作用：错误原因列表，成功为空列表。
def allocation_issues(T, Q, L, La, q, completion_time=None, t=None):
    T = np.asarray(T)
    if T.shape != np.asarray(Q).shape or not np.isfinite(T).all():
        return ["矩阵形状错误或包含非有限数值"]
    # 分配和时间使用原数值容差；它只容忍求解浮点误差，不改变模型公式。
    tol = 1e-5
    issues = []
    if np.any(T < -tol) or np.any(np.abs(T - np.rint(T)) > tol):
        issues.append("分配量不是非负整数")
    if not np.allclose(T.sum(axis=0), L, rtol=0, atol=tol):
        issues.append("任务需求未全部满足")
    if np.any(T.sum(axis=1) > np.asarray(La) + tol):
        issues.append("服务容量超限")
    if np.any((T > tol) & (np.asarray(Q) < q - 1e-9)):
        issues.append("使用了低于资质门槛的服务")
    if t is not None and (completion_time is None or not np.isfinite(completion_time)
                          or completion_time > t + tol):
        issues.append("完成时间超限或无效")
    return issues


# --- run_directory ---
# 创建指定目录或带 UTC 时间戳的独立输出目录，避免默认覆盖其他运行。
# 参数 group：输出类别或组名。
# 参数 output_dir：用户指定目录；None 时使用默认 UTC 时间戳目录。
# 返回/副作用：已创建的 pathlib.Path。
def run_directory(group, output_dir=None):
    if output_dir is not None:
        path = Path(output_dir).expanduser().resolve()
    else:
        # 默认目录标识用 UTC，和用户本地时区显示不同，但不影响输入和结果。
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        path = OUTPUT_DIR / group / stamp
    path.mkdir(parents=True, exist_ok=True)
    return path


# --- json_value ---
# 递归把 NumPy、路径和非有限数转为标准 JSON 可表示的对象。
# 参数 value：需要转换为JSON的任意值。
# 返回/副作用：标准 JSON 可表示的值；非有限浮点数为 None。
def json_value(value):
    if isinstance(value, (np.ndarray, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, list):
        return [json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, np.generic):
        return json_value(value.item())
    # 标准 JSON 不允许 NaN/Inf，用 null 明确记录缺失结果。
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


# --- write_json ---
# 建立父目录并以 UTF-8 写严格 JSON，禁止把 NaN/Inf 写成非法 JSON 数值。
# 参数 path：输入/输出文件或目录 Path。
# 参数 data：要序列化的结果字典。
# 返回/副作用：None；文件写入。
def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_value(data), ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")


# --- environment_record ---
# 记录求解运行的 Python、系统和六个依赖包版本，不执行求解。
# 返回/副作用：Python/平台/包版本字典，依赖缺少时版本查询会报错。
def environment_record():
    from importlib.metadata import version
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in
                         ("numpy", "pandas", "matplotlib", "scipy", "pulp", "gurobipy")}}


# --- save_instance ---
# 保存实际质量、耗时矩阵及所有其他输入参数，便于严格复用和追溯。
# 参数 path：输入/输出文件或目录 Path。
# 参数 instance：统一模型输入字典；包含 Q1/Q2/L/La/t/q/P/结构/循环次数。
# 返回/副作用：None；生成 Q1.npy/Q2.npy/parameters.json。
def save_instance(path, instance):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    # 保存实际使用的输入，保留原随机分布，不用裁剪或重采样来掩盖无效实例。
    np.save(path / "Q1.npy", instance["Q1"])
    np.save(path / "Q2.npy", instance["Q2"])
    write_json(path / "parameters.json", {key: value for key, value in instance.items()
                                          if key not in ("Q1", "Q2")})


# --- profile_parser ---
# 生成基本案例共用的 profile、quiet、output-dir 命令行选项。
# 参数 description：命令行用途说明。
# 返回/副作用：argparse.ArgumentParser。
def profile_parser(description):
    import argparse
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--profile", choices=("paper", "original"), default="paper",
                        help="paper 对齐已核实的论文数值；original 保留原始输入。")
    parser.add_argument("--quiet", action="store_true", help="隐藏 Gurobi 求解日志。")
    parser.add_argument("--output-dir", help="输出目录；默认每次生成独立目录。")
    return parser


# --- save_basic_result ---
# 保存单结构案例的原输入、分配、质量和求解毫秒，并打印目录。
# 参数 name：显示标题或案例输出类别名。
# 参数 args：入口解析后的选项或透明转发参数。
# 参数 Q1：m×n 单位质量/资质矩阵。
# 参数 Q2：m×n 单位资源耗时矩阵，要求正且有限。
# 参数 L：n 项整数任务需求，约束 T 的列和。
# 参数 La：m 项整数服务容量，限制 T 的行和。
# 参数 t：任务完成时间上限，单位与时间矩阵相同。
# 参数 q：最低质量门槛；现有模型允许 Q=q。
# 参数 T：m×n 资源分配矩阵，元素表示原子工作量数量。
# 参数 objective：本模型的已计算质量目标值。
# 参数 seconds：求解秒数，保存时换算为毫秒。
# 参数 extra：本函数使用的参数，含义由调用处与文件头给出。
# 返回/副作用：None；文件保存并打印。
def save_basic_result(name, args, Q1, Q2, L, La, t, q, T, objective, seconds, **extra):
    directory = run_directory("basic/" + name, args.output_dir)
    instance = dict(Q1=Q1, Q2=Q2, L=L, La=La, t=t, q=q, profile=args.profile, **extra)
    save_instance(directory, instance)
    np.savetxt(directory / "T.csv", T, delimiter=",", fmt="%.10g")
    write_json(directory / "result.json", dict(objective=objective, solution_time_ms=seconds * 1000,
                                               solver="GUROBI", environment=environment_record()))
    print("结果与实际参数保存至：", directory)
