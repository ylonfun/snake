"""Evaluate a saved CatMouse3D genome with fixed seeds and prey settings."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

from snake3d.config import CatMouseConfig, stage_overrides
from snake3d.env import CatMouseEnv
from snake3d.evolve import _run_episode, config_kwargs, load_genome, rule_summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genome", type=Path, required=True)
    parser.add_argument("--stage", default="full", choices=("stage0", "full"))
    parser.add_argument("--prey-type", choices=("apple", "mouse"), default="mouse")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-episode-steps", type=int, default=240)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--map", default="catmouse_v1")
    parser.add_argument("--cat-speed", type=float, default=None)
    parser.add_argument("--cat-speed-range", type=float, nargs=2, default=None,
                        metavar=("LOW", "HIGH"))
    parser.add_argument("--mouse-speed-range", type=float, nargs=2, default=None,
                        metavar=("LOW", "HIGH"))
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if args.max_episode_steps < 1:
        parser.error("--max-episode-steps must be at least 1")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    try:
        overrides = stage_overrides(args.stage)
        config = CatMouseConfig(
            **overrides,
            prey_type=args.prey_type,
            max_episode_steps=args.max_episode_steps,
            **config_kwargs(args),
        )
    except ValueError as exc:
        parser.error(str(exc))

    weights, bias = load_genome(args.genome, config)
    env = CatMouseEnv(config)
    try:
        results = [
            _run_episode(env, weights, bias, args.seed + episode)
            for episode in range(args.episodes)
        ]
    finally:
        env.close()

    captures = [int(result[1]) for result in results]
    first_steps = [int(result[2]) for result in results]
    collisions = [int(result[3]) for result in results]
    metrics = {
        "genome": str(args.genome),
        "stage": args.stage,
        "prey_type": args.prey_type,
        "seed": args.seed,
        "episodes": args.episodes,
        "max_episode_steps": args.max_episode_steps,
        "rules": rule_summary(config),
        # 回合制下抓到即胜：胜率 = 成功率。
        "win_rate": float(
            sum(capture > 0 for capture in captures) / args.episodes
        ),
        "success_rate": float(
            sum(capture > 0 for capture in captures) / args.episodes
        ),
        "mean_captures": float(sum(captures) / args.episodes),
        "mean_fitness": float(
            sum(result[0] for result in results) / args.episodes
        ),
        # 没抓到的局按整局步数计入，因此这个数越小代表追得越快。
        "mean_first_capture_steps": float(sum(first_steps) / args.episodes),
        "mean_collisions": float(sum(collisions) / args.episodes),
        "captures": captures,
        "first_capture_steps": first_steps,
        "collisions": collisions,
    }
    output = json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())