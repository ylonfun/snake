"""追击段「卡住」统计（诊断脚本）：看见鼠期间猫速度 ≈ 0 连续 ≥ N 步的次数与总时长。
用法：python _scratch/stuck_diag.py --games 300 --workers 12
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snake3d.config import CatMouseConfig, observation_dim  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402
from snake3d.evolve import CatPolicy, _instinct_genome, load_genome_policy  # noqa: E402


def _one(task):
    kind, seed, genome = task
    config = CatMouseConfig(prey_type="mouse", max_episode_steps=240)
    env = CatMouseEnv(config)
    try:
        if kind == "patrol_instinct":
            policy = CatPolicy(*_instinct_genome(observation_dim(config)), config, patrol=True)
        else:
            policy = load_genome_policy(genome, config)
        obs, info = env.reset(seed=seed)
        policy.reset()
        run = 0
        stuck_events = []  # (start_step, length)
        stuck_visible = 0
        visible_steps = 0
        hunt = 0
        while True:
            obs, _r, terminated, truncated, info = env.step(policy.act(obs))
            if info["phase"] == "hunt":
                hunt += 1
                v = int(bool(info["prey_visible"]))
                visible_steps += v
                speed = float(np.hypot((float(obs[4]) - 0.5) * 3.6, (float(obs[5]) - 0.5) * 3.6))
                if v and speed < 0.25:
                    run += 1
                    stuck_visible += 1
                else:
                    if run >= 10:
                        stuck_events.append((hunt - run, run))
                    run = 0
            if terminated or truncated:
                break
        if run >= 10:
            stuck_events.append((hunt - run, run))
        return {
            "seed": seed,
            "captured": int(info["captures"]) > 0,
            "visible_steps": visible_steps,
            "stuck_steps": stuck_visible,
            "stuck_events": len(stuck_events),
            "longest": max((n for _s, n in stuck_events), default=0),
            "collisions": int(info["collisions"]),
            "steps": int(info["steps"]),
        }
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--genome", type=Path, default=Path("artifacts/evolution_catmodel_v2/best_genome.npz"))
    args = parser.parse_args()
    seeds = [args.seed + i for i in range(args.games)]
    tasks = [("patrol_instinct", s, None) for s in seeds] + [("genome", s, str(args.genome)) for s in seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_one, tasks))
    out = {}
    for label, chunk in (("巡游·本能", results[: len(seeds)]), ("进化猫·巡游", results[len(seeds):])):
        seen = [r for r in chunk if r["visible_steps"] > 0]
        stuck_games = [r for r in seen if r["stuck_events"] > 0]
        long_games = [r for r in seen if r["longest"] >= 30]
        wins = [r for r in chunk if r["captured"]]
        s = {
            "games": len(chunk),
            "win_rate": len(wins) / len(chunk),
            "seen_games": len(seen),
            "games_with_stuck": len(stuck_games),
            "games_with_stuck_share_of_seen": len(stuck_games) / max(1, len(seen)),
            "games_with_long_stuck_3s": len(long_games),
            "stuck_steps_mean_when_stuck": float(np.mean([r["stuck_steps"] for r in stuck_games])) if stuck_games else 0.0,
            "stuck_steps_mean_all_seen": float(np.mean([r["stuck_steps"] for r in seen])),
            "win_rate_seen_with_stuck": (sum(r["captured"] for r in stuck_games) / len(stuck_games)) if stuck_games else None,
            "win_rate_seen_without_stuck": (sum(r["captured"] for r in seen if r["stuck_events"] == 0) / max(1, len([r for r in seen if r["stuck_events"] == 0]))),
            "win_rate_long_stuck": (sum(r["captured"] for r in long_games) / len(long_games)) if long_games else None,
            "steps_mean_win": float(np.mean([r["steps"] for r in wins])) if wins else None,
        }
        out[label] = s
        print(f"== {label}: 胜率 {s['win_rate']:.3f}  看见过的局 {s['seen_games']}  其中有卡住 {s['games_with_stuck']}（{s['games_with_stuck_share_of_seen']:.2f}）"
              f"  卡 ≥ 3 s 的局 {s['games_with_long_stuck_3s']}")
        print(f"     卡住的局平均卡 {s['stuck_steps_mean_when_stuck']:.1f} 步；所有看见过的局平均卡 {s['stuck_steps_mean_all_seen']:.1f} 步；"
              f"卡住的局胜率 {s['win_rate_seen_with_stuck']}  不卡的局胜率 {s['win_rate_seen_without_stuck']}  卡≥3 s 的局胜率 {s['win_rate_long_stuck']}")
    Path("_scratch/stuck_diag.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
