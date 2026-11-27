# ================ 详细中文说明（2026-11-20，仅注释） ================
# 文件：ECARGO/PSO_S1234.py
# 职责：新增随机键粒子群：个体最优、全局最优引导位置和速度更新。
# 输入：同一 S1234 模型输入、粒子数、迭代数、惯性/学习系数、速度上限及 seed。
# 输出：run/solve 返回 (整数 T,原质量目标,浮点毫秒)；记录收敛过程。
# 求解器：核心搜索不调用数学规划求解器；连续随机键会解码为整数分配。
# 随机与场景：局部 RNG；位置裁剪到 [0,1]，撞到边界的速度置零。
# 说明：本轮只更正/增加#注释；完整目录、接口和运行命令见项目文件完整说明.md。
"""图 8 SCOS-S1234 的随机键粒子群；解码得到整数 T，不调用 Gurobi。"""
from time import perf_counter

import numpy as np

from ECARGO.solvers.heuristics.common import S1234Search


# 类 PSO：继承S1234Search共用模型评价，仅实现自己的搜索策略。
class PSO(S1234Search):
    # --- PSO.__init__ ---
    # 保存构造参数并建立本对象需要的状态；构造本身不等于完成一次求解。
    # 参数 swarm_size：PSO 粒子数量。
    # 参数 iterations：PSO 更新次数。
    # 参数 inertia：旧速度的保留系数。
    # 参数 cognitive：向自身最优位置的学习系数。
    # 参数 social：向全局最优位置的学习系数。
    # 参数 velocity_limit：随机键每维速度绝对上限。
    # 参数 seed：随机种子；未指定时按相应入口的随机策略生成或保持。
    # 参数 args：十二项S1234模型位置参数。
    # 返回/副作用：不返回计算解；状态保存在对象属性。
    def __init__(self, *args, swarm_size=50, iterations=100, inertia=0.7298,
                 cognitive=1.49618, social=1.49618, velocity_limit=0.2, seed=None):
        super().__init__(*args, seed=seed)
        if swarm_size < 2 or iterations < 0 or not all(np.isfinite(value) and value >= 0
                for value in (inertia, cognitive, social)) or not np.isfinite(velocity_limit) or velocity_limit <= 0:
            raise ValueError("粒子至少 2、迭代非负、系数为非负有限数、速度上限为正有限数。")
        self.swarm_size, self.iterations = swarm_size, iterations
        self.inertia, self.cognitive, self.social = inertia, cognitive, social
        self.velocity_limit = velocity_limit

    # --- PSO.run ---
    # 执行初始化和迭代搜索，选择满足原约束的最佳结果并记录实际耗时。
    # 返回/副作用：run/solve 返回 (整数 T,原质量目标,浮点毫秒)；记录收敛过程。
    def run(self):
        start = perf_counter()
        positions = self.rng.random((self.swarm_size, self.dimension))
        # 初始速度各维在正负速度上限间均匀采样。
        velocities = self.rng.uniform(-self.velocity_limit, self.velocity_limit, positions.shape)
        # 个体最优位置单独复制，不能随当前 positions 的更新被覆盖。
        personal_positions = positions.copy()
        personal_results = [self.evaluate(keys) for keys in positions]
        best_index = min(range(self.swarm_size), key=lambda i: personal_results[i][0])
        best, best_position = personal_results[best_index], personal_positions[best_index].copy()
        self.record(0, best)
        for iteration in range(1, self.iterations + 1):
            r1, r2 = self.rng.random(positions.shape), self.rng.random(positions.shape)
            # 标准个体/群体学习更新：旧速度 + 向个人最优 + 向全局最优。
            velocities = (self.inertia * velocities
                          + self.cognitive * r1 * (personal_positions - positions)
                          + self.social * r2 * (best_position - positions))
            # 限制随机键每维移动幅度，vmax 默认 0.2。
            velocities = np.clip(velocities, -self.velocity_limit, self.velocity_limit)
            proposed = positions + velocities
            # 越过 [0,1] 的位置将被裁剪，同时清零对应速度，防止持续撞边界。
            velocities[(proposed < 0) | (proposed > 1)] = 0
            positions = np.clip(proposed, 0, 1)
            for i, keys in enumerate(positions):
                result = self.evaluate(keys)
                # 按同一约束优先规则更新 pbest，不能由高质量但违规的解替换可行解。
                if result[0] < personal_results[i][0]:
                    personal_results[i] = result
                    personal_positions[i] = keys.copy()
                if personal_results[i][0] < best[0]:
                    best, best_position = personal_results[i], personal_positions[i].copy()
            self.record(iteration, best)
        return self.finish(best, start)

    solve = run


# 直接运行入口：仅在作为脚本执行时触发；被其他模块导入不会自动跑实验。
# 入口行为：同一 S1234 模型输入、粒子数、迭代数、惯性/学习系数、速度上限及 seed。；run/solve 返回 (整数 T,原质量目标,浮点毫秒)；记录收敛过程。
def main():
    from ECARGO.runners.heuristic import main
    raise SystemExit(main("PSO"))


if __name__ == "__main__":
    main()
