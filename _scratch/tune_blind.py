"""临时调参：猫「看不见老鼠」时该怎么办——直行，还是持续转向扫视？

同一批种子下比较解析追击与内置本能的几种盲区行为，输出猫的胜率。
用法（项目根目录）：
    $env:SDL_VIDEODRIVER="dummy"; .venv\\Scripts\\python.exe _scratch\\tune_blind.py
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from snake3d.config import CatMouseConfig  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402
from snake3d.evolve import _instinct_genome, _policy_action  # noqa: E402

EPISODES = int(sys.argv[1]) if len(sys.argv) > 1 else 30
SEED = 2000


def oracle_factory(blind_turn: float):
    def policy(obs, env):
        config = env.config
        index = 6 + 2 * (config.n_segments - 1)
        dx = (float(obs[index]) - 0.5) * 32.0
        dy = (float(obs[index + 1]) - 0.5) * 32.0
        if float(obs[-1]) < 0.5 or (abs(dx) < 1e-9 and abs(dy) < 1e-9):
            return np.array([blind_turn, 1.0], dtype=np.float32)
        yaw = math.atan2(2.0 * float(obs[2]) - 1.0, 2.0 * float(obs[3]) - 1.0)
        error = (math.atan2(dy, dx) - yaw + math.pi) % (2.0 * math.pi) - math.pi
        return np.array([float(np.clip(2.0 * error, -1.0, 1.0)), 1.0], dtype=np.float32)

    return policy


def instinct_factory(bias_turn: float):
    def factory(config):
        weights, bias = _instinct_genome(33)
        # 看不见老鼠（末位标志 = 0）→ 转向 = tanh(bias_turn)；看得见 → 偏置被抵消，纯追击。
        weights[0, 32] = -bias_turn
        bias[0] = bias_turn
        return lambda obs, env: _policy_action(weights, bias, obs, config)

    return factory


def evaluate(name: str, make_policy) -> None:
    config = CatMouseConfig()
    env = CatMouseEnv(config)
    policy = make_policy(config)
    wins, steps_needed, visible, collisions = 0, [], 0, 0
    try:
        for episode in range(EPISODES):
            obs, info = env.reset(seed=SEED + episode)
            while True:
                obs, _, terminated, truncated, info = env.step(policy(obs, env))
                visible += int(bool(info["prey_visible"]))
                if terminated or truncated:
                    break
            wins += int(info["captures"] > 0)
            steps_needed.append(info["capture_steps"][0] if info["capture_steps"] else 240)
            collisions += int(info["collisions"])
    finally:
        env.close()
    print(
        f"{name:<28s} 胜率 {wins / EPISODES:5.2f}  "
        f"均步(含输) {np.mean(steps_needed):6.1f}  "
        f"看见占比 {visible / (EPISODES * 240):4.2f}  均碰撞 {collisions / EPISODES:6.1f}",
        flush=True,
    )


if __name__ == "__main__":
    print(f"episodes={EPISODES} seed={SEED}")
    for turn in (0.0, 0.5, 0.8, 1.0, -0.8):
        evaluate(f"解析追击 盲区转向={turn:+.1f}", lambda config, t=turn: oracle_factory(t))
    for bias in (0.0, 0.6, 1.0, 1.5, -1.0):
        evaluate(f"内置本能 盲区偏置={bias:+.1f}", lambda config, b=bias: instinct_factory(b)(config))
