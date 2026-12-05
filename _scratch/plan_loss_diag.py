"""计划策略的败局分解：看见太晚 / 追丢 / 卡住。
用法：python _scratch/plan_loss_diag.py --plan "spin 6.283; steer 0.40" --names 产品脚本 [--games 300]
输出：按「结局 × 原因」计数，并列出看见却输的局的明细（首见步、可见步数、首见时猫/鼠位置与距离、丢失后最近距离）。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "_scratch"))

from snake3d.config import CatMouseConfig  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402
from snake3d.evolve import CatPolicy, _instinct_genome, load_genome_policy  # noqa: E402
from patrol_v2 import PlanCat  # noqa: E402


def _one(task):
    plan, seed, genome = task
    config = CatMouseConfig(prey_type="mouse", max_episode_steps=240)
    env = CatMouseEnv(config)
    try:
        if genome:
            policy = load_genome_policy(genome, config)
        else:
            policy = PlanCat(plan, config) if plan else CatPolicy(*_instinct_genome(19), config, patrol=True)
        obs, info = env.reset(seed=seed)
        policy.reset()
        first_vis = None
        vis_steps = 0
        last_vis = None
        first_cat = first_prey = None
        first_d = None
        min_d_vis = 9.9
        min_d_after = 9.9
        stuck = 0
        max_stuck = 0
        slow_steps = 0
        hunt = 0
        prev_pos = None
        while True:
            obs, _r, terminated, truncated, info = env.step(policy.act(obs))
            if info["phase"] == "hunt":
                hunt += 1
                head = np.array(env._head_position())
                prey = np.array(env._prey_position())
                d = float(np.linalg.norm(prey - head))
                vis = bool(info["prey_visible"])
                if vis:
                    vis_steps += 1
                    last_vis = hunt
                    if first_vis is None:
                        first_vis = hunt
                        first_cat = (round(float(head[0]), 2), round(float(head[1]), 2))
                        first_prey = (round(float(prey[0]), 2), round(float(prey[1]), 2))
                        first_d = round(d, 2)
                    min_d_vis = min(min_d_vis, d)
                else:
                    min_d_after = min(min_d_after, d)
                if prev_pos is not None:
                    speed = float(np.linalg.norm(head - prev_pos)) / 0.1
                    if speed < 0.25:
                        stuck += 1
                        max_stuck = max(max_stuck, stuck)
                    else:
                        stuck = 0
                prev_pos = head
            if terminated or truncated:
                break
        cap = int(info["captures"]) > 0
        row = {"seed": seed, "cap": cap, "hunt": hunt, "first": first_vis, "vis": vis_steps, "last": last_vis,
               "cat": first_cat, "prey": first_prey, "d": first_d, "min_vis": round(min_d_vis, 2),
               "min_after": round(min_d_after, 2), "max_stuck": max_stuck, "coll": int(info["collisions"]),
               "steps": int(info["steps"])}
        return row
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", default=None)
    parser.add_argument("--genome", default=None)
    parser.add_argument("--names", default="plan")
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    tasks = [(args.plan, args.seed + i, args.genome) for i in range(args.games)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_one, tasks))
    wins = [r for r in rows if r["cap"]]
    losses = [r for r in rows if not r["cap"]]
    never = [r for r in losses if r["first"] is None]
    seen = [r for r in losses if r["first"] is not None]
    late = [r for r in seen if r["first"] > 100]
    lost_mid = [r for r in seen if r["vis"] < r["hunt"] - r["first"] - 5]
    stucked = [r for r in seen if r["max_stuck"] >= 10]
    print(f"== {args.names}: 胜 {len(wins)}/{len(rows)}（{len(wins)/len(rows):.3f}）  输 {len(losses)} = 从未看见 {len(never)} + 看见却输 {len(seen)}"
          f"（首见 >100 步 {len(late)}；中途跟丢 {len(lost_mid)}；卡住 ≥1 s {len(stucked)}）")
    if wins:
        print(f"   赢局：首见中位 {np.median([r['first'] for r in wins]):.0f}，首见时距离中位 {np.median([r['d'] for r in wins]):.2f} m，追击步数中位 "
              f"{np.median([r['steps'] - 96 - r['first'] for r in wins]):.0f}")
    if seen:
        print(f"   看见却输：首见中位 {np.median([r['first'] for r in seen]):.0f}，可见步数中位 {np.median([r['vis'] for r in seen]):.0f}，"
              f"首见距离中位 {np.median([r['d'] for r in seen]):.2f} m，可见期最近中位 {np.median([r['min_vis'] for r in seen]):.2f} m，"
              f"跟丢后最近中位 {np.median([r['min_after'] for r in seen]):.2f} m，碰撞 {np.mean([r['coll'] for r in seen]):.1f}")
        qs = {}
        for r in seen:
            q = f"{'1' if r['prey'][0] < 0 else '0'}{'1' if r['prey'][1] < 0 else '0'}"
            qs[q] = qs.get(q, 0) + 1
        print(f"   看见却输的鼠首见位置象限 {qs}")
        for r in sorted(seen, key=lambda r: (r["first"] is None, r["first"]))[:25]:
            print(f"     seed {r['seed']} 首见 {r['first']:3d} 可见 {r['vis']:3d} 末见 {r['last']} 首见 d {r['d']:4.2f} 最近 {r['min_vis']:4.2f} "
                  f"跟丢后 {r['min_after']:4.2f} 卡 {r['max_stuck']:2d} 碰撞 {r['coll']:2d} 猫 {r['cat']} 鼠 {r['prey']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
