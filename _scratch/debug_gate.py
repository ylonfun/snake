"""临时调试：猫正对猫门直行时，头部位置如何变化。"""
from __future__ import annotations

import math
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import mujoco
import numpy as np

from snake3d.config import CatMouseConfig
from snake3d.env import CatMouseEnv

env = CatMouseEnv(CatMouseConfig())
env.reset(seed=5)
env.data.qpos[env._root_x] = 0.0
env.data.qpos[env._root_y] = 5.5
env.data.qpos[env._root_yaw] = -math.pi / 2
mujoco.mj_forward(env.model, env.data)
env._head_path.clear()
env._head_path.append(env._head_position())
print("start head", env._head_position(), "yaw", env.data.qpos[env._root_yaw])
print("obstacles:")
for s in env.obstacles:
    print("  ", s.kind, s.center, s.half, round(s.yaw, 3), round(s.radius, 3))
for step in range(1, 207):
    obs, reward, term, trunc, info = env.step(np.array([0.0, 1.0]))
    if step % 10 == 0 or term:
        head = env._head_position()
        print(step, info["phase"], np.round(head, 3), "yaw", round(float(env.data.qpos[env._root_yaw]), 3),
              "vel", np.round(env._head_velocity(), 3), "col", info["collision"], "outcome", info["outcome"])
    if term:
        break
