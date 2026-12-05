"""用产品 SearchPlan / CatPolicy 评测搜索计划（诊断脚本，不改产品代码）。

与 eval_pursuit「进化猫」同一口径：猫用 artifacts/evolution_catmodel_v2/best_genome.npz 的
追击权重 + patrol=True + 指定计划；看见鼠走基因，看不见走计划。
额外记录：从未看见比例、首见中位步、结束时鼠所在象限（未抓到的局）、重规划次数。
用法：
  python _scratch/plan_eval.py --plan "spin 6.283; steer auto" --plan "spin 6.283; navif 0 -5; spin 6.283; steer auto" \
      --names 场心A 条件B --games 300 --workers 12 --out _scratch/plan_eval_scripted.json
  可选：--mouse-genome 路径（学习型鼠）、--cat-speed / --mouse-speed（速度档）、--genome（猫基因）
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
from snake3d.evolve import CatPolicy, load_genome  # noqa: E402


def _one(task):
    plan, seed, mouse_path, cat_speed, mouse_speed, genome_path = task
    config = CatMouseConfig(
        prey_type="mouse",
        max_episode_steps=240,
        **({"max_speed": cat_speed} if cat_speed else {}),
        **({"mouse_flee_speed": mouse_speed} if mouse_speed else {}),
    )
    env = CatMouseEnv(config)
    weights, bias = load_genome(genome_path, config)
    mouse = load_mouse_genome(mouse_path) if mouse_path else None  # 学习型鼠（可选）
    try:
        policy = CatPolicy(weights, bias, config, patrol=True, plan=plan)
        obs, info = env.reset(seed=seed)
        policy.reset()
        hunt_steps = visible_steps = 0
        first_visible = None
        while True:
            obs, _r, terminated, truncated, info = env.step(
                policy.act(obs), mouse_action=mouse.act(env) if mouse is not None else None
            )
            if info["phase"] == "hunt":
                hunt_steps += 1
                v = int(bool(info["prey_visible"]))
                visible_steps += v
                if v and first_visible is None:
                    first_visible = hunt_steps
            if terminated or truncated:
                break
        captured = int(info["captures"]) > 0
        mouse_pos = env._prey_position()
        return {
            "captured": captured,
            "visible_steps": visible_steps,
            "first_visible": first_visible,
            "hunt_steps": hunt_steps,
            "capture_steps": int(info["steps"]),
            "collisions": int(info["collisions"]),
            "nav_replans": int(policy.search.replans) if policy.search is not None else 0,
            "seen_hunt": bool(policy.search.seen_hunt) if policy.search is not None else False,
            "mouse_quadrant": (int(mouse_pos[0] > 0), int(mouse_pos[1] > 0)),
            "mouse_xy": (round(float(mouse_pos[0]), 2), round(float(mouse_pos[1]), 2)),
            "head_xy": (round(float(env._head_position()[0]), 2), round(float(env._head_position()[1]), 2)),
            "mouse_dist_center": float(math.hypot(mouse_pos[0], mouse_pos[1])),
        }
    finally:
        env.close()


def _quadrant_name(q) -> str:
    return ("右" if q[0] else "左") + ("上" if q[1] else "下")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--plan", action="append", required=True)
    parser.add_argument("--names", action="append", default=[])
    parser.add_argument("--genome", type=Path, default=Path("artifacts/evolution_catmodel_v2/best_genome.npz"))
    parser.add_argument("--mouse-genome", type=Path, default=None,
                        help="可选：用学习型鼠代替脚本鼠")
    parser.add_argument("--cat-speed", type=float, default=None, help="可选：固定猫速（泛化口径）")
    parser.add_argument("--mouse-speed", type=float, default=None, help="可选：固定鼠速（泛化口径）")
    parser.add_argument("--out", type=Path, default=Path("_scratch/plan_eval.json"))
    args = parser.parse_args()
    seeds = [args.seed + i for i in range(args.games)]
    mouse_arg = str(args.mouse_genome) if args.mouse_genome else None
    genome_arg = str(args.genome)
    tasks = [
        (plan, seed, mouse_arg, args.cat_speed, args.mouse_speed, genome_arg)
        for plan in args.plan
        for seed in seeds
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_one, tasks))
    per = len(seeds)
    summary = []
    for index, plan in enumerate(args.plan):
        chunk = results[index * per:(index + 1) * per]
        wins = sum(r["captured"] for r in chunk)
        never = sum(1 for r in chunk if r["visible_steps"] == 0)
        lost = [r for r in chunk if r["visible_steps"] > 0 and not r["captured"]]
        name = args.names[index] if index < len(args.names) else plan
        quadrants = {}
        for r in chunk:
            if not r["captured"]:
                qn = _quadrant_name(r["mouse_quadrant"])
                quadrants[qn] = quadrants.get(qn, 0) + 1
        seen_first = [r["first_visible"] for r in chunk if r["first_visible"] is not None]
        never_positions = [r["mouse_xy"] for r in chunk if r["visible_steps"] == 0]
        # 1.6 m 网格聚合「从未看见」局结束时鼠的位置，看它躲在哪些区域
        clusters: dict[str, int] = {}
        for mx, my in never_positions:
            key = f"({math.floor(mx / 1.6) * 1.6:+.0f},{math.floor(my / 1.6) * 1.6:+.0f})"
            clusters[key] = clusters.get(key, 0) + 1
        clusters = dict(sorted(clusters.items(), key=lambda kv: -kv[1])[:6])
        block_games = sum(1 for r in chunk if r["nav_replans"] > 0)
        row = {
            "name": name,
            "plan": plan,
            "mouse": mouse_arg,
            "cat_speed": args.cat_speed,
            "mouse_speed": args.mouse_speed,
            "games": per,
            "win_rate": wins / per,
            "wins": wins,
            "never_saw": never / per,
            "saw_but_lost": len(lost) / per,
            "first_visible_median_seen": float(np.median(seen_first)) if seen_first else None,
            "first_visible_p90_seen": float(np.percentile(seen_first, 90)) if seen_first else None,
            "steps_mean_win": float(np.mean([r["capture_steps"] for r in chunk if r["captured"]])) if wins else None,
            "collisions_mean": float(np.mean([r["collisions"] for r in chunk])),
            "nav_replans_mean": float(np.mean([r["nav_replans"] for r in chunk])),
            "mouse_quadrant_when_lost": quadrants,
            "block_entered_games": block_games,
            "never_seen_clusters_1p6m": clusters,
            "mouse_dist_center_median_never_saw": float(np.median([r["mouse_dist_center"] for r in chunk if r["visible_steps"] == 0]))
            if never else None,
        }
        summary.append(row)
        print(f"{name[:28]:28s} 胜率 {row['win_rate']:.3f}（{wins}/{per}） 从未看见 {row['never_saw']:.2f} "
              f"见过又丢 {row['saw_but_lost']:.2f} 首见中位 {row['first_visible_median_seen'] and round(row['first_visible_median_seen'], 1)} "
              f"赢局步数 {row['steps_mean_win'] and round(row['steps_mean_win'], 1)} 碰撞 {row['collisions_mean']:.1f} "
              f"重规划 {row['nav_replans_mean']:.2f} 进条件块 {block_games} 局 输局鼠象限 {quadrants}\n"
              f"{'':28s} 从未看见局的鼠位置（1.6 m 格，前 6）：{clusters}")
    out = args.out
    if out.exists():
        try:
            previous = json.loads(out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous = []
        summary = previous + summary
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("写入", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
