"""临时调参：鼠的扇形视角取多宽、丢了视线记多久，脚本老鼠才不至于一戳就倒？

固定两个「笨猫」基线（解析追击、内置本能，都是看得见才追、看不见满舵扫视），
在不同鼠视角配置下量猫的胜率。用法（项目根目录）：
    $env:SDL_VIDEODRIVER="dummy"; .venv\\Scripts\\python.exe _scratch\\tune_mouse_view.py [局数]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from snake3d.config import CatMouseConfig  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402
from snake3d.diagnose_stage0 import oracle_action  # noqa: E402
from snake3d.evolve import _instinct_genome, _policy_action  # noqa: E402

EPISODES = int(sys.argv[1]) if len(sys.argv) > 1 else 30
SEED = 2000


def instinct(config):
    weights, bias = _instinct_genome(33)
    return lambda obs, env: _policy_action(weights, bias, obs, config)


def oracle_policy(config):
    return lambda obs, env: oracle_action(obs, config.n_segments)


def evaluate(name: str, config: CatMouseConfig, policy) -> dict:
    env = CatMouseEnv(config)
    act = policy(config)
    wins, collisions, flee_steps, nest_steps, seen = 0, 0, 0, 0, 0
    try:
        for episode in range(EPISODES):
            obs, info = env.reset(seed=SEED + episode)
            while True:
                obs, _, terminated, truncated, info = env.step(act(obs, env))
                flee_steps += int(info["prey_state"] == "flee")
                nest_steps += int(bool(info["prey_in_nest"]))
                seen += int(bool(info["mouse_sees_cat"]))
                if terminated or truncated:
                    break
            wins += int(info["captures"] > 0)
            collisions += int(info["collisions"])
    finally:
        env.close()
    total = EPISODES * 240
    print(
        f"{name:<30s} 猫胜率 {wins / EPISODES:5.2f}  均碰撞 {collisions / EPISODES:6.1f}  "
        f"鼠逃跑占比 {flee_steps / total:4.2f}  鼠在巢占比 {nest_steps / total:4.2f}  "
        f"鼠看见猫占比 {seen / total:4.2f}",
        flush=True,
    )
    return {"win_rate": wins / EPISODES}


if __name__ == "__main__":
    print(f"episodes={EPISODES} seed={SEED}")
    for fov, memory in ((360.0, 2.0), (200.0, 2.0), (270.0, 2.0), (300.0, 2.0), (270.0, 4.0)):
        config = CatMouseConfig(mouse_fov_deg=fov, mouse_threat_memory=memory)
        evaluate(f"解析追击 鼠视角 {fov:.0f}° 记忆 {memory:.0f}s", config, oracle_policy)
        evaluate(f"内置本能 鼠视角 {fov:.0f}° 记忆 {memory:.0f}s", config, instinct)
