"""多猫多鼠评测：同一套猫策略跑 N 局，统计抓完率 / 逐鼠捕获 / 首抓步数。

用法：
  python _scratch/multi_eval.py --cats 1 --mice 2 --games 200 --seed 2000
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import statistics
import sys
from pathlib import Path

import numpy as np

from snake3d.config import CatMouseConfig
from snake3d.evolve import CatPolicy

_GENOME = None
_CONFIG = None
_ARGS = None
_ENV = None


def _init(args) -> None:
    global _GENOME, _CONFIG, _ARGS, _ENV
    from snake3d.multi_env import MultiCatMouseEnv

    _ARGS = args
    _CONFIG = CatMouseConfig()
    data = np.load(args.genome)
    _GENOME = (data["weights"], data["bias"])
    _ENV = MultiCatMouseEnv(
        _CONFIG,
        n_cats=args.cats,
        n_mice=args.mice,
        mouse_alarm=args.alarm,
        mouse_spread=args.spread,
        cat_spacing=(args.spacing if args.spacing else 1.4),
    )


def _run_chunk(seeds: list[int]) -> list[dict]:
    config = _CONFIG
    weights, bias = _GENOME
    env = _ENV
    policies = []
    guard_plan = getattr(_ARGS, "plan_guard", None)
    for index in range(_ARGS.cats):
        plan = guard_plan if (index > 0 and guard_plan) else _ARGS.plan
        policies.append(CatPolicy(weights, bias, config, patrol=True, plan=plan))
    rows = []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        for policy in policies:
            policy.reset()
        done = False
        steps = 0
        while not done:
            actions = np.stack([policies[i].act(obs[i]) for i in range(_ARGS.cats)])
            obs, _rewards, terminated, truncated, info = env.step(actions)
            steps += 1
            done = terminated or truncated
        rows.append(
            {
                "seed": seed,
                "outcome": info["outcome"],
                "captures": info["captures"],
                "first": info["first_capture_step"],
                "steps": steps,
                "collisions": info["collisions"],
                "events": info["capture_events"],
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cats", type=int, default=1)
    parser.add_argument("--mice", type=int, default=1)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--alarm", action="store_true")
    parser.add_argument("--spread", action="store_true")
    parser.add_argument("--plan", default=None)
    parser.add_argument("--plan-guard", dest="plan_guard", default=None)
    parser.add_argument("--spacing", type=float, default=None)
    parser.add_argument("--genome", default="artifacts/evolution_catmodel_v2/best_genome.npz")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    seeds = list(range(args.seed, args.seed + args.games))
    chunks = [seeds[i:: args.workers] for i in range(args.workers)]
    with mp.Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        parts = pool.map(_run_chunk, chunks)
    rows = [row for part in parts for row in part]
    rows.sort(key=lambda row: row["seed"])

    games = len(rows)
    all_caught = sum(1 for row in rows if row["outcome"] == "cat") / games
    mean_captures = statistics.fmean(row["captures"] for row in rows) / args.mice
    firsts = [row["first"] for row in rows if row["first"] is not None]
    never = sum(1 for row in rows if row["captures"] == 0) / games
    print(
        f"{args.cats} 猫 × {args.mice} 鼠 | {games} 局 seed {args.seed}"
        f"{' | 鼠队警觉' if args.alarm else ''}\n"
        f"  抓完率 {all_caught:.3f}  平均捕获 {mean_captures:.3f}  零捕获 {never:.3f}  "
        f"首抓中位 {statistics.median(firsts) if firsts else None}  "
        f"碰撞均值 {statistics.fmean(row['collisions'] for row in rows):.2f}"
    )
    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {
                    "cats": args.cats,
                    "mice": args.mice,
                    "games": games,
                    "seed": args.seed,
                    "alarm": args.alarm,
                    "plan": args.plan,
                    "all_caught": all_caught,
                    "mean_captures": mean_captures,
                    "zero_capture": never,
                    "first_median": statistics.median(firsts) if firsts else None,
                    "collisions_mean": statistics.fmean(row["collisions"] for row in rows),
                    "rows": rows,
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        print(f"  写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
