"""纯追捕版统一评测：不死亡、吃得到、追得快。

主指标是「首次捕获所用步数」——越小代表蛇越快控制好身体抓到老鼠。
对比解析追击 oracle、内置追食本能、随机动作，以及可选的进化基因。
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from snake3d.config import Snake3DConfig, observation_dim, stage_overrides
from snake3d.diagnose_stage0 import oracle_action
from snake3d.env import Snake3DEnv
from snake3d.evolve import _instinct_genome, _policy_action, load_genome


def _instinct_policy(obs_dim: int, config: Snake3DConfig):
    weights, bias = _instinct_genome(obs_dim)
    return lambda obs, env: _policy_action(weights, bias, obs, config)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prey-type", choices=("apple", "mouse"), default="mouse")
    parser.add_argument("--stage", choices=("stage0", "full"), default="full")
    parser.add_argument("--games", type=int, default=5)
    parser.add_argument("--max-episode-steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--genome", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("artifacts/pursuit_report.json"))
    return parser


def _run_policy(
    config: Snake3DConfig,
    act_fn,
    games: int,
    seed: int,
) -> dict:
    env = Snake3DEnv(config)
    captures, first_steps, all_capture_steps, collisions = [], [], [], []
    try:
        for episode in range(games):
            obs, info = env.reset(seed=seed + episode)
            while True:
                action = act_fn(obs, env)
                obs, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            capture_steps = list(info["capture_steps"])
            captures.append(int(info["captures"]))
            first_steps.append(capture_steps[0] if capture_steps else int(info["steps"]))
            all_capture_steps.extend(capture_steps)
            collisions.append(int(info["collisions"]))
    finally:
        env.close()

    n = max(1, games)
    return {
        "games": games,
        "success_rate": float(sum(c > 0 for c in captures) / n),
        "mean_captures": float(sum(captures) / n),
        "total_captures": int(sum(captures)),
        "mean_first_capture_steps": float(sum(first_steps) / n),
        "mean_capture_steps": (
            float(sum(all_capture_steps) / len(all_capture_steps))
            if all_capture_steps
            else None
        ),
        "mean_collisions": float(sum(collisions) / n),
        "captures": captures,
        "first_capture_steps": first_steps,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.games < 1 or args.max_episode_steps < 1:
        parser.error("--games and --max-episode-steps must be positive")

    config = Snake3DConfig(
        **stage_overrides(args.stage),
        prey_type=args.prey_type,
        max_episode_steps=args.max_episode_steps,
    )
    obs_dim = observation_dim(config)

    policies: list[tuple[str, object]] = [
        (
            "oracle 解析追击",
            lambda obs, env: oracle_action(obs, config.n_segments),
        ),
        ("内置追食本能", _instinct_policy(obs_dim, config)),
        ("随机动作", lambda obs, env: env.action_space.sample()),
    ]
    if args.genome is not None:
        weights, bias = load_genome(args.genome, config)
        policies.append(
            (
                f"进化基因 {args.genome.name}",
                lambda obs, env: _policy_action(weights, bias, obs, config),
            )
        )

    results = {
        name: _run_policy(config, act_fn, args.games, args.seed)
        for name, act_fn in policies
    }
    report = {
        "prey_type": args.prey_type,
        "stage": args.stage,
        "seed": args.seed,
        "max_episode_steps": args.max_episode_steps,
        "observation_dim": obs_dim,
        "action_dim": 2,
        "policies": results,
    }

    print(
        f"{'策略':<28s} {'成功率':>7s} {'均捕获':>8s} {'首次捕获步数':>13s} "
        f"{'平均捕获步数':>13s} {'碰撞':>7s}"
    )
    print("-" * 84)
    for name, r in results.items():
        mean_all = (
            f"{r['mean_capture_steps']:.1f}"
            if r["mean_capture_steps"] is not None
            else "--"
        )
        print(
            f"{name:<28s} {r['success_rate']:>7.2f} {r['mean_captures']:>8.2f} "
            f"{r['mean_first_capture_steps']:>13.1f} {mean_all:>13s} "
            f"{r['mean_collisions']:>7.1f}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\n报告已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
