"""Diagnose stage0 learnability with oracle-pursuit and random policies."""

from __future__ import annotations

import math

import numpy as np

from snake3d.config import CatMouseConfig, stage_overrides
from snake3d.env import CatMouseEnv


def oracle_action(obs: np.ndarray, n_segments: int) -> np.ndarray:
    """解析追击：只用观测里的老鼠方位转向。观测最后一位是「老鼠是否可见」。

    猫有扇形视角，看不见身后的老鼠——这时观测里的方位是 0，直接照着转等于
    朝东硬拐，直行又会一头顶在墙上。所以看不见时满舵转向，用视野扫场地。
    """
    idx = 6 + 2 * (n_segments - 1)
    dx = (float(obs[idx]) - 0.5) * 32.0
    dy = (float(obs[idx + 1]) - 0.5) * 32.0
    if float(obs[-1]) < 0.5 or (abs(dx) < 1e-9 and abs(dy) < 1e-9):
        return np.array([1.0, 1.0], dtype=np.float32)
    sin_yaw = 2.0 * float(obs[2]) - 1.0
    cos_yaw = 2.0 * float(obs[3]) - 1.0
    yaw = math.atan2(sin_yaw, cos_yaw)
    target = math.atan2(dy, dx)
    err = (target - yaw + math.pi) % (2.0 * math.pi) - math.pi
    turn = float(np.clip(2.0 * err, -1.0, 1.0))
    return np.array([turn, 1.0], dtype=np.float32)


def run(policy: str, episodes: int, seed: int, prey_speed: float | None = None, detail: bool = False) -> None:
    overrides = stage_overrides("stage0")
    if prey_speed is not None:
        overrides["prey_speed"] = prey_speed
    config = CatMouseConfig(**overrides)  # 回合长度用配置默认值（240 步）
    env = CatMouseEnv(config=config)
    try:
        captures = []
        lengths = []
        first_steps = []
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed + episode)
            done = False
            steps = 0
            while not done:
                if policy == "oracle":
                    action = oracle_action(obs, config.n_segments)
                else:
                    action = env.action_space.sample()
                obs, _, terminated, truncated, info = env.step(action)
                steps += 1
                done = terminated or truncated
                if detail and steps % 100 == 0:
                    head = env._head_position()
                    prey = env._prey_position()
                    dist = float(np.linalg.norm(prey - head))
                    speed = float(np.linalg.norm(env._head_velocity()))
                    print(
                        f"  step={steps} dist={dist:.2f} head_speed={speed:.3f} "
                        f"head=({head[0]:.2f},{head[1]:.2f}) prey=({prey[0]:.2f},{prey[1]:.2f}) "
                        f"captures={info['captures']}"
                    )
            capture_steps = list(info["capture_steps"])
            first_steps.append(capture_steps[0] if capture_steps else steps)
            captures.append(info["captures"])
            lengths.append(steps)
        success = sum(c >= 1 for c in captures) / episodes
        print(
            f"{policy}: episodes={episodes} win_rate={success:.2f} "
            f"mean_captures={np.mean(captures):.2f} max_captures={max(captures)} "
            f"mean_length={np.mean(lengths):.0f} "
            f"mean_first_capture_steps={np.mean(first_steps):.1f}"
        )
    finally:
        env.close()


if __name__ == "__main__":
    run("oracle", episodes=1, seed=1000, detail=True)
    run("oracle", episodes=20, seed=1000)
    run("random", episodes=20, seed=1000)