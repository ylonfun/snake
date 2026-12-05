"""猫抓老鼠环境冒烟测试（无头）：观测维度、形状收集、回合规则、巢穴门控、单向屏障。"""
from __future__ import annotations

import math
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np

from snake3d.config import CatMouseConfig, observation_dim
from snake3d.env import CatMouseEnv

failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not condition:
        failures.append(name)


def drive_to(env: CatMouseEnv, target: np.ndarray, steps: int) -> None:
    """最简单的追逐控制器：朝目标转向、全速前进。"""
    for _ in range(steps):
        head = env._head_position()
        yaw = float(env.data.qpos[env._root_yaw])
        desired = math.atan2(target[1] - head[1], target[0] - head[0])
        diff = (desired - yaw + math.pi) % (2 * math.pi) - math.pi
        env.step(np.array([np.clip(diff / 0.3, -1.0, 1.0), 1.0], dtype=np.float64))


def place_cat(env: CatMouseEnv, head_x: float, head_y: float, yaw: float) -> None:
    """把猫头放到指定位置与朝向（身体沿头后方伸直，调用方保证 3.4 m 身长不进墙）。"""
    import mujoco

    env.data.qpos[env._root_x] = head_x
    env.data.qpos[env._root_y] = head_y
    env.data.qpos[env._root_yaw] = yaw
    env.data.qvel[env._root_vx] = 0.0
    env.data.qvel[env._root_vy] = 0.0
    mujoco.mj_forward(env.model, env.data)
    env._head_path.clear()
    env._head_path.append(env._head_position())


def main() -> int:
    config = CatMouseConfig()
    env = CatMouseEnv(config)
    obs, info = env.reset(seed=0)

    check("观测维度 = 33", obs.shape == (33,), f"shape={obs.shape}, fn={observation_dim(config)}")
    check("地形障碍 8 个（catmouse_v1：5 段墙 + 3 个掩体）", len(env.obstacles) == 8, f"{len(env.obstacles)}")
    check("巢穴围墙 16 段", len(env.nest_walls) == 16, f"{len(env.nest_walls)}")
    check("巢穴是圆形 r=0.8", env.nest is not None and env.nest.kind == "circle"
          and abs(env.nest.radius - 0.8) < 1e-9)
    check("info 含新字段", all(k in info for k in (
        "prey_visible", "prey_in_nest", "nest_stay_time", "phase", "outcome",
        "cat_speed", "mouse_speed")), f"keys={sorted(info)}")
    check("reset 后处于准备阶段", info["phase"] == "prep", info["phase"])

    # ---- 1. 随机策略跑完一局：回合应在 240 步内结束，奖励只在追捕阶段给 ----
    rng = np.random.default_rng(1)
    rewards, phases, visibles = [], [], []
    done, steps = False, 0
    while not done:
        obs, reward, terminated, truncated, info = env.step(rng.uniform(-1, 1, 2))
        rewards.append(reward); phases.append(info["phase"]); visibles.append(info["prey_visible"])
        done = terminated or truncated
        steps += 1
    check("回合在 240 步结束", steps == 240, f"steps={steps}")
    check("准备阶段 96 步且奖励为 0", phases[:96] == ["prep"] * 96 and all(r == 0 for r in rewards[:96]),
          f"prep={phases.count('prep')}")
    check("追捕阶段 144 步", phases[96:] == ["hunt"] * 144, f"hunt={phases.count('hunt')}")
    check("胜负已判定", info["outcome"] in ("cat", "mouse"), f"outcome={info['outcome']}")
    check("总奖励 = ±1（稀疏）", abs(sum(rewards)) == 1.0, f"sum={sum(rewards)}")
    check("视角确实会看不见老鼠", 0 < sum(visibles) < len(visibles),
          f"visible {sum(visibles)}/{len(visibles)}")

    # ---- 2. 巢穴门控：把老鼠放进巢心，不给速度 → T_in 后被赶出；冷却期内进不去 ----
    env.reset(seed=2)
    nest_center = np.asarray(config.mouse_nest_center, dtype=np.float64)
    env._set_prey_position(nest_center)
    env.mouse.observe_motion(nest_center, np.zeros(2))
    expelled_step, stay_max = None, 0.0
    for step in range(80):
        _, _, _, _, info = env.step(np.zeros(2), mouse_action=np.zeros(2))
        stay_max = max(stay_max, info["nest_stay_time"])
        if info["prey_in_nest"] is False and expelled_step is None and step > 0:
            expelled_step = step
            break
    check("巢内待满 5 秒后开始被往外赶", expelled_step is not None and 50 <= expelled_step <= 75,
          f"expelled at step {expelled_step}, stay_max={stay_max:.2f}")
    dist_after = float(np.linalg.norm(env._prey_position() - nest_center))
    check("被赶出后已在巢外", dist_after > config.mouse_nest_radius, f"dist={dist_after:.3f}")
    check("离巢后进入冷却期", info["nest_cooldown_remaining"] > 0.0,
          f"cooldown={info['nest_cooldown_remaining']:.2f}")

    # 冷却期内一直往巢心冲：应被挡在边界外
    min_dist = 99.0
    for _ in range(30):
        to_center = nest_center - env._prey_position()
        velocity = to_center / max(np.linalg.norm(to_center), 1e-9) * config.mouse_flee_speed
        _, _, _, _, info = env.step(np.zeros(2), mouse_action=velocity)
        min_dist = min(min_dist, float(np.linalg.norm(env._prey_position() - nest_center)))
    check("冷却期内冲不进巢", min_dist >= config.mouse_nest_radius - 1e-3, f"min_dist={min_dist:.3f}")

    # 冷却结束后可以再进
    for _ in range(25):
        to_center = nest_center - env._prey_position()
        velocity = to_center / max(np.linalg.norm(to_center), 1e-9) * config.mouse_flee_speed
        _, _, _, _, info = env.step(np.zeros(2), mouse_action=velocity)
    check("冷却结束后能再进巢", info["prey_in_nest"], f"dist={np.linalg.norm(env._prey_position() - nest_center):.3f}")

    # ---- 3. 单向屏障：猫从巢北 3 m 外正对巢心全速冲，绝不能进入巢穴 ----
    env.reset(seed=3)
    place_cat(env, nest_center[0], nest_center[1] + 3.0, -math.pi / 2)
    closest = 99.0
    for _ in range(96):  # 跳过准备阶段
        env.step(np.zeros(2))
    for _ in range(120):
        drive_to(env, nest_center, 1)
        closest = min(closest, float(np.linalg.norm(env._head_position() - nest_center)))
    expected = config.mouse_nest_radius + config.nest_wall_thickness + config.segment_radius
    check("猫被巢穴围墙挡在外面", expected - 0.03 <= closest <= expected + 0.25,
          f"closest={closest:.3f}, 理论最小={expected:.3f}")

    # ---- 4. 鼠道与猫门的物理验证 ----
    def gap_trial(gap_x: float, gap_y: float) -> float:
        """猫从墙北侧 0.6 m 处正对全速直行 110 步，返回最终头部 y。"""
        env.reset(seed=5)
        place_cat(env, gap_x, gap_y + 0.6, -math.pi / 2)
        for _ in range(96):
            env.step(np.zeros(2))
        for _ in range(110):
            env.step(np.array([0.0, 1.0]))
        return float(env._head_position()[1])

    gate_y = gap_trial(0.0, 3.0)
    gap_y = gap_trial(-3.99, 3.0)
    check("猫能穿过 80 cm 猫门", gate_y < 3.0 - 0.6, f"head_y={gate_y:.3f}")
    check("猫穿不过 22 cm 鼠道", gap_y > 3.0 + 0.1, f"head_y={gap_y:.3f}")

    print("\nFAILED:" if failures else "\nALL PASS", failures or "")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
