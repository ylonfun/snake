"""多猫多鼠环境的冒烟测试：跑几局，检查维度、捕获、奖励与终止。

用法：python _scratch/multi_smoke.py [--mice 2] [--cats 1] [--games 5]
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from snake3d.config import CatMouseConfig
from snake3d.evolve import load_genome_policy, DEFAULT_SEARCH_PLAN
from snake3d.multi_env import MultiCatMouseEnv


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mice", type=int, default=2)
    parser.add_argument("--cats", type=int, default=1)
    parser.add_argument("--games", type=int, default=5)
    parser.add_argument("--seed", type=int, default=9000)
    parser.add_argument("--genome", default="artifacts/evolution_catmodel_v2/best_genome.npz")
    parser.add_argument("--plan", default=None)
    args = parser.parse_args()

    config = CatMouseConfig()
    env = MultiCatMouseEnv(config, n_cats=args.cats, n_mice=args.mice)
    policies = [
        load_genome_policy(args.genome, config) if args.genome else None
        for _ in range(args.cats)
    ]
    if args.plan is not None:
        from snake3d.evolve import CatPolicy
        policies = []
        for path in [args.genome] * args.cats:
            weights = np.load(path)
            policies.append(
                CatPolicy(weights["weights"], weights["bias"], config, patrol=True, plan=args.plan)
            )

    results = []
    for game in range(args.games):
        seed = args.seed + game
        obs, info = env.reset(seed=seed)
        if len(obs) != args.cats:
            raise AssertionError(f"expected {args.cats} observations, got {len(obs)}")
        for policy in policies:
            policy.reset()
        done = False
        total = np.zeros(args.cats)
        steps = 0
        while not done:
            actions = np.stack([policies[i].act(obs[i]) for i in range(args.cats)])
            obs, rewards, terminated, truncated, info = env.step(actions)
            total += np.asarray(rewards)
            steps += 1
            done = terminated or truncated
            if steps > config.max_episode_steps + 5:
                raise AssertionError("episode did not terminate at the step limit")
        results.append((info["outcome"], info["captures"], steps, info["first_capture_step"]))
        print(
            f"game {game}: outcome={info['outcome']} captures={info['captures']}/{args.mice} "
            f"steps={steps} first={info['first_capture_step']} reward={total.tolist()} "
            f"collisions={info['collisions']}"
        )
    wins = sum(1 for r in results if r[0] == "cat")
    print(f"\n{args.cats} cat(s) x {args.mice} mouse/mice: {wins}/{args.games} 全部抓到")
    return 0


if __name__ == "__main__":
    sys.exit(main())
