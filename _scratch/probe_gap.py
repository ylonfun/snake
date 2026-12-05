"""可行性探针：多节猫（蛇形）身体能否物理穿过指定宽度的直缝。

现有配置：身体节半径 0.12（直径 0.24），老鼠球半径 0.22（直径 0.44）。
需求 5 要求"老鼠能过、猫不能过"，前提是缝宽落在两者直径之间——先实测猫的真实可通过缝宽。

做法：把 build_mujoco_xml 的三个障碍替换成两道平行薄墙（留出宽度 g 的直缝），
猫头从 x=-3 正对缝、全速直行 150 步，报告头部最终 x（>0.5 即穿过）。
"""
import math
import re
import sys

import mujoco
import numpy as np

sys.path.insert(0, ".")
from snake3d.config import CatMouseConfig  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402

ARENA = 8.0
THICK = 0.15  # 半厚
HALF_SPAN = ARENA - THICK


def build_with_gap(g: float) -> CatMouseEnv:
    cfg = CatMouseConfig(enable_obstacles=False, prey_type="mouse")
    model_mod = None
    import snake3d.env as env_mod  # noqa: E402  env 用 from .model import 直接绑定了名字

    original = env_mod.build_mujoco_xml

    def patched(config):
        xml = original(config)
        half_len = (HALF_SPAN - g / 2.0) / 2.0
        centre = (HALF_SPAN + g / 2.0) / 2.0
        gap_geoms = (
            f'    <geom name="obstacle_gap_n" type="box" pos="0 {centre} 0.35" '
            f'size="{THICK} {half_len} 0.35" rgba="0.4 0.3 0.2 1"/>\n'
            f'    <geom name="obstacle_gap_s" type="box" pos="0 {-centre} 0.35" '
            f'size="{THICK} {half_len} 0.35" rgba="0.4 0.3 0.2 1"/>'
        )
        return xml.replace('    <geom name="ground"', gap_geoms + '\n    <geom name="ground"', 1)

    env_mod.build_mujoco_xml = patched
    try:
        env = CatMouseEnv(cfg)
    finally:
        env_mod.build_mujoco_xml = original
    # 断言缝确实进入了模型，否则数据无效
    names = {
        mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        for i in range(env.model.ngeom)
    }
    assert {"obstacle_gap_n", "obstacle_gap_s"} <= names, "gap geoms missing"
    return env


def run(g: float, steps: int = 150) -> dict:
    env = build_with_gap(g)
    env.reset(seed=0)
    env.data.qpos[env._root_x] = -3.0
    env.data.qpos[env._root_y] = 0.0
    env.data.qpos[env._root_yaw] = 0.0
    mujoco.mj_forward(env.model, env.data)
    env._head_path.clear()
    env._head_path.append(env._head_position())
    for _ in range(steps):
        env.step(np.array([0.0, 1.0], dtype=np.float32))
    head = env._head_position()
    return {"gap": g, "head_x": round(float(head[0]), 3),
            "head_y": round(float(head[1]), 3),
            "passed": bool(head[0] > 0.5), "collisions": env._collisions}


if __name__ == "__main__":
    cat_dia = 2 * CatMouseConfig().segment_radius
    mouse_dia = 2 * CatMouseConfig().prey_radius
    print(f"猫身体直径 {cat_dia:.3f} m / 老鼠球直径 {mouse_dia:.3f} m / 体长 "
          f"{CatMouseConfig().n_segments * CatMouseConfig().segment_length:.2f} m")
    print(f"{'缝宽':>6} {'头最终x':>8} {'头y':>7} {'穿过':>5} {'碰撞步':>6}")
    for g in (0.16, 0.18, 0.20, 0.22, 0.23, 0.24, 0.25, 0.26, 0.28, 0.30, 0.40, 0.60):
        r = run(g)
        print(f"{r['gap']:>6.2f} {r['head_x']:>8.3f} {r['head_y']:>7.3f} "
              f"{str(r['passed']):>5} {r['collisions']:>6}")
