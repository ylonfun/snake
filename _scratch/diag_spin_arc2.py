"""列出模型几何体 + 打印 spin_arc 两种方向在「纯搜索」下的轨迹形状（诊断脚本）。"""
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

config = CatMouseConfig(prey_type="mouse", max_episode_steps=240)
env = CatMouseEnv(config)
m = env.model
print("几何体（type: 2=球 3=胶囊 5=圆柱 6=盒）：")
for i in range(m.ngeom):
    body = m.body(m.geom_bodyid[i])
    if body.name and ("segment" in body.name or "cat" in body.name or "mouse" in body.name):
        continue
    print(f"  geom {i:2d} body={body.name!r:22s} type={m.geom_type[i]} pos={np.round(m.geom_pos[i], 2)} size={np.round(m.geom_size[i], 2)}")
print("场地/巢：", config.mouse_nest_center, config.mouse_nest_radius, "视野", config.fov_deg, config.view_range)

for mode in ("spin_arc35", "spin_arc35r"):
    # 用一个「鼠永远看不见」的假环境不行，改为直接看猫的搜索轨迹（忽略看见鼠的情况，只打前 150 步）
    obs, info = env.reset(seed=2000)
    cat = PatrolCat(mode)
    cat.reset()
    pts = []
    for _ in range(150):
        obs, _r, terminated, truncated, info = env.step(cat.act(obs))
        if info["phase"] == "hunt" and not info["prey_visible"]:
            pts.append(((float(obs[0]) - 0.5) * 16.0, (float(obs[1]) - 0.5) * 16.0))
        if terminated or truncated:
            break
    xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
    print(f"{mode}: 搜索段 {len(pts)} 步, x ∈ [{xs.min():.2f},{xs.max():.2f}] y ∈ [{ys.min():.2f},{ys.max():.2f}]")
    print("   ", " ".join(f"({x:.1f},{y:.1f})" for x, y in pts[8::12]))
env.close()
