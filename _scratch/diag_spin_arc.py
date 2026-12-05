"""spin_arc35 的轨迹诊断：量它的实际搜索圈半径、离场心距离、撞了什么（诊断脚本）。"""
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

mode = sys.argv[1] if len(sys.argv) > 1 else "spin_arc35"
games = int(sys.argv[2]) if len(sys.argv) > 2 else 40
config = CatMouseConfig(prey_type="mouse", max_episode_steps=240)
env = CatMouseEnv(config)
print("模型里的几何体：")
for i in range(env.model.ngeom):
    g = env.model.geom_bodyid[i]
    name = env.model.body(g).name if g >= 0 else "?"
    pos = env.model.geom_pos[i]
    size = env.model.geom_size[i]
    if name and ("obstacle" in name or "nest" in name or "wall" in name or "block" in name):
        print(f"  geom {i} body={name} type={env.model.geom_type[i]} pos={np.round(pos, 2)} size={np.round(size, 2)}")

radii, dists, hits = [], [], {}
turn_hist = []
for seed in range(2000, 2000 + games):
    obs, info = env.reset(seed=seed)
    cat = PatrolCat(mode)
    cat.reset()
    xs, ys, speeds = [], [], []
    while True:
        obs, _r, terminated, truncated, info = env.step(cat.act(obs))
        if info["phase"] == "hunt" and not info["prey_visible"]:
            xs.append((float(obs[0]) - 0.5) * 16.0)
            ys.append((float(obs[1]) - 0.5) * 16.0)
            turn_hist.append((cat.accum_turn, round(math.hypot(float(obs[4]), float(obs[5])), 2)))
        if terminated or truncated:
            break
    if len(xs) > 30:
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        radii.append(float(np.mean(np.hypot(np.array(xs) - cx, np.array(ys) - cy))))
        dists.append(float(np.mean(np.hypot(np.array(xs), np.array(ys)))))
        if seed == 2000:
            print(f"seed 2000 搜索段轨迹 {len(xs)} 步：质心 ({cx:.2f}, {cy:.2f})，"
                  f"x ∈ [{min(xs):.1f}, {max(xs):.1f}]，y ∈ [{min(ys):.1f}, {max(ys):.1f}]")
            # 每隔 20 步打一个点
            print("  ", " ".join(f"({x:.1f},{y:.1f})" for x, y in zip(xs[::20], ys[::20])))
print(f"{mode}：{len(radii)} 局有搜索段；搜索圈平均半径 {np.mean(radii):.2f} m，离场心平均 {np.mean(dists):.2f} m")
print(f"  搜索段实际速度（米/秒，抽样）：{sorted(set(s for _, s in turn_hist))[:12]}")
print(f"  累计转角随步数（前 60 步抽样）：{[t for t, _ in turn_hist[:60:6]]}")
env.close()
