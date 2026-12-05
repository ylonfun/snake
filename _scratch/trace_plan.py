"""回放一局，打印猫的轨迹与看见鼠的时刻（诊断脚本）。用法：
python _scratch/trace_plan.py --plan "spin -0.42; goto -0.054 3.268; spin 1.393; steer 0.132" --seed 2003 --every 6
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "_scratch"))

from snake3d.config import CatMouseConfig  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402
from patrol_v2 import PlanCat  # noqa: E402
from ceiling_diag import CeilingCat  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", default="steer 0.4")
    parser.add_argument("--ceiling", default=None, help="oracle / oracle_naive / omni_pursuit：全知追踪回放")
    parser.add_argument("--seed", type=int, default=2003)
    parser.add_argument("--every", type=int, default=6)
    args = parser.parse_args()
    config = CatMouseConfig(prey_type="mouse", max_episode_steps=240)
    env = CatMouseEnv(config)
    try:
        cat = CeilingCat(args.ceiling, config, env) if args.ceiling else PlanCat(args.plan, config)
        obs, info = env.reset(seed=args.seed)
        cat.reset()
        prey0 = env._prey_position()
        print(f"seed {args.seed}: 鼠出生 ({prey0[0]:.2f}, {prey0[1]:.2f})")
        t = 0
        while True:
            obs, _r, terminated, truncated, info = env.step(cat.act(obs))
            if info["phase"] == "hunt":
                if t % args.every == 0:
                    x, y, yaw, visible, front, left, right = PlanCat._decode(obs)
                    prey = env._prey_position()
                    print(f"t={t:3d} 猫头 ({x:5.2f},{y:5.2f}) 朝向 {math.degrees(yaw):6.1f}° " + (f"动作idx {cat.index} " if not args.ceiling else "") +
                          f"可见 {int(visible)} 前净空 {front:4.1f} 左 {left:4.1f} 右 {right:4.1f} 鼠 ({prey[0]:5.2f},{prey[1]:5.2f}) d={np.linalg.norm(prey - np.array([x, y])):5.2f} 碰撞 {info['collisions']} 状态 {info['prey_state']}")
                t += 1
            if terminated or truncated:
                break
        print(f"结束：抓到 {info['captures']} 步数 {info['steps']} 碰撞 {info['collisions']}")
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
