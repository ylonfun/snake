"""给 _advance_prey 加探针，找出鼠位置跳变的那一步（诊断脚本）。
用法：python _scratch/prey_jump_probe.py --seed 2020 --ceiling oracle_naive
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
from ceiling_diag import CeilingCat  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--ceiling", default="oracle_naive")
    args = parser.parse_args()
    config = CatMouseConfig(prey_type="mouse", max_episode_steps=240)
    env = CatMouseEnv(config)
    try:
        cat = CeilingCat(args.ceiling, config, env)
        obs, info = env.reset(seed=args.seed)
        cat.reset()
        original = env._advance_prey
        t = 0
        last = env._prey_position().copy()

        def probed(position, desired, dt):
            before = np.array(position, dtype=float)
            updated, actual = original(position, desired, dt)
            jump = float(np.linalg.norm(updated - before))
            if jump > 0.2:
                print(f"t={t} 跳变 {jump:.2f} m：before ({before[0]:.2f},{before[1]:.2f}) after ({updated[0]:.2f},{updated[1]:.2f}) "
                      f"desired ({desired[0]:.2f},{desired[1]:.2f}) actual ({actual[0]:.1f},{actual[1]:.1f}) "
                      f"state {env.mouse.state.value} heading {math.degrees(env.mouse.heading):.0f}°")
            return updated, actual

        env._advance_prey = probed
        while True:
            obs, _r, terminated, truncated, info = env.step(cat.act(obs))
            if info["phase"] == "hunt":
                t += 1
            if terminated or truncated:
                break
        print("done")
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
