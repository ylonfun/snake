"""「从未看见」的鼠到底在哪：对给定搜索计划跑 N 局，记录从未被看见的局里鼠的位置轨迹摘要。

输出：每局一行（只在从未看见时保留）：鼠在追捕开始 / 中点 / 结束时的位置、
与猫的最小距离、是否曾经进入猫的 8 m 几何范围（= 被挡而不是太远）、所在象限。
用法：python _scratch/never_seen_where.py --games 300 --plan "spin 6.283; nav 0 -5; spin 6.283; steer 0.4" [--mouse-genome ...]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snake3d.config import CatMouseConfig  # noqa: E402
from snake3d.coevolve import load_mouse_genome  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402
from _scratch.patrol_v2 import PlanCat, nav_map  # noqa: E402


def _one(task):
    plan, seed, mouse_path = task
    config = CatMouseConfig(prey_type="mouse", max_episode_steps=240)
    env = CatMouseEnv(config)
    mouse = load_mouse_genome(mouse_path) if mouse_path else None
    try:
        cat = PlanCat(plan, config, nav=nav_map(env))
        obs, info = env.reset(seed=seed)
        cat.reset()
        hunt_steps = 0
        seen = False
        samples = []
        min_dist = math.inf
        within_range = False
        while True:
            obs, _r, terminated, truncated, info = env.step(
                cat.act(obs), mouse_action=mouse.act(env) if mouse is not None else None
            )
            if info["phase"] == "hunt":
                hunt_steps += 1
                m = env._prey_position()
                h = env._head_position()
                d = float(np.linalg.norm(m - h))
                min_dist = min(min_dist, d)
                within_range = within_range or d <= 8.0
                if hunt_steps % 24 == 1:
                    samples.append((round(float(m[0]), 2), round(float(m[1]), 2), round(d, 2)))
                seen = seen or bool(info["prey_visible"])
            if terminated or truncated:
                break
        row = {
            "seed": seed,
            "captured": int(info["captures"]) > 0,
            "seen": seen,
            "min_dist": round(min_dist, 2) if hunt_steps else None,
            "within_range": within_range,
            "samples": samples,
        }
        return row
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--mouse-genome", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("_scratch/never_seen_where.json"))
    args = parser.parse_args()
    mouse_arg = str(args.mouse_genome) if args.mouse_genome else None
    tasks = [(args.plan, args.seed + i, mouse_arg) for i in range(args.games)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_one, tasks))
    never = [r for r in rows if not r["seen"]]
    print(f"总局 {len(rows)}  抓到 {sum(r['captured'] for r in rows)}  看见过 {sum(r['seen'] for r in rows)}  从未看见 {len(never)}")
    if never:
        in_range = sum(1 for r in never if r["within_range"])
        print(f"从未看见中：曾进入 8 m 几何范围（被挡）{in_range}，始终 > 8 m（太远）{len(never) - in_range}")
        ends = {}
        for r in never:
            last = r["samples"][-1] if r["samples"] else None
            key = "无采样"
            if last is not None:
                key = ("x≥0" if last[0] >= 0 else "x<0") + (" y≥0" if last[1] >= 0 else " y<0")
            ends[key] = ends.get(key, 0) + 1
        print("从未看见的局：追捕结束时鼠所在象限", ends)
        by_min = {"≤4": 0, "4–6": 0, "6–8": 0, ">8": 0}
        for r in never:
            d = r["min_dist"] if r["min_dist"] is not None else 99
            by_min["≤4" if d <= 4 else "4–6" if d <= 6 else "6–8" if d <= 8 else ">8"] += 1
        print("从未看见的局：全程与猫最小距离分布", by_min)
        print("样例（seed, 最小距离, 鼠位置采样 [x, y, 与猫距离]）:")
        for r in never[:12]:
            print(" ", r["seed"], r["min_dist"], r["samples"][:4])
    args.out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print("写入", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
