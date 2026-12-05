"""调试巡游脚本：把一局里猫的位置、速度、朝向、是否看见鼠打出来（上帝视角，仅诊断）。"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "_scratch"))

from snake3d.config import CatMouseConfig  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402
from patrol_baseline import PatrolCat  # noqa: E402

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
mode = sys.argv[2] if len(sys.argv) > 2 else "sweep2"
config = CatMouseConfig(prey_type="mouse", max_episode_steps=240)
env = CatMouseEnv(config)
cat = PatrolCat(mode)
obs, info = env.reset(seed=seed)
cat.reset()
for step in range(240):
    before = env._head_position().copy()
    yaw = float(env.data.qpos[env._root_yaw])
    obs, _r, terminated, truncated, info = env.step(cat.act(obs))
    after = env._head_position()
    speed = float(np.linalg.norm(after - before)) / config.dt
    if step % 8 == 0 or terminated:
        prey = env._prey_position()
        print(f"{step:3d} {info['phase']:4s} cat=({after[0]:5.1f},{after[1]:5.1f}) yaw={math.degrees(yaw):6.0f} v={speed:4.1f} "
              f"act={cat.act.__name__ if False else ''}mouse=({prey[0]:5.1f},{prey[1]:5.1f}) d={info['distance_to_prey']:4.1f} "
              f"vis={int(info['prey_visible'])} state={info['prey_state']} coll={info['collisions']} "
              f"clr=({obs[12]*4:.1f},{obs[14]*4:.1f},{obs[16]*4:.1f})")
    if terminated or truncated:
        break
print("outcome:", info["outcome"], "captures:", info["captures"], "steps:", info["steps"])
