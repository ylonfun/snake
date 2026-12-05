"""追捕段长度敏感性扫描：准备阶段固定 96 步，追捕段取 144–360 步，看产品策略的胜率曲线。
用法：python _scratch/hunt_length_sweep.py --games 300 --workers 12 --hunts 144 180 216 252 288 360
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snake3d.config import CatMouseConfig, observation_dim  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402
from snake3d.evolve import CatPolicy, _instinct_genome, load_genome_policy  # noqa: E402

PREP = 96


def _one(task):
    kind, hunt, seed, genome = task
    limit = PREP + hunt
    config = CatMouseConfig(prey_type="mouse", max_episode_steps=limit, prep_fraction=PREP / limit)
    env = CatMouseEnv(config)
    try:
        if kind == "genome":
            policy = load_genome_policy(genome, config)
        else:
            policy = CatPolicy(*_instinct_genome(observation_dim(config)), config, patrol=True)
        obs, info = env.reset(seed=seed)
        policy.reset()
        vis = 0
        first = None
        hunt_steps = 0
        while True:
            obs, _r, terminated, truncated, info = env.step(policy.act(obs))
            if info["phase"] == "hunt":
                hunt_steps += 1
                if info["prey_visible"]:
                    vis += 1
                    if first is None:
                        first = hunt_steps
            if terminated or truncated:
                break
        return {"cap": int(info["captures"]) > 0, "vis": vis, "first": first, "hunt": hunt_steps,
                "steps": int(info["steps"]), "coll": int(info["collisions"])}
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--hunts", type=int, nargs="+", default=[144, 180, 216, 252, 288, 360])
    parser.add_argument("--genome", type=Path, default=Path("artifacts/evolution_catmodel_v2/best_genome.npz"))
    args = parser.parse_args()
    print("追捕段(步) | 进化猫·巡游 胜率 / 从未看见 / 赢局追捕步数 | 巡游·本能 胜率 / 从未看见")
    rows = []
    for hunt in args.hunts:
        tasks = [(k, hunt, args.seed + i, str(args.genome)) for k in ("genome", "instinct") for i in range(args.games)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            res = list(pool.map(_one, tasks))
        cells = []
        for j in range(2):
            chunk = res[j * args.games:(j + 1) * args.games]
            wins = sum(r["cap"] for r in chunk)
            never = sum(1 for r in chunk if r["vis"] == 0)
            hs = np.mean([r["steps"] - PREP for r in chunk if r["cap"]]) if wins else float("nan")
            cells.append((wins / args.games, never / args.games, hs))
            rows.append({"hunt": hunt, "kind": ("genome", "instinct")[j], "win": wins / args.games, "never": never / args.games, "hunt_steps": hs})
        print(f"{hunt:4d}（{hunt/10:.1f} s） | {cells[0][0]:.3f} / {cells[0][1]:.2f} / {cells[0][2]:.0f} | {cells[1][0]:.3f} / {cells[1][1]:.2f}")
    import json
    Path("_scratch/hunt_length_sweep.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
