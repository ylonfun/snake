"""Evolve linear Snake3D policies and collect successful prey-capture replays."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import tempfile

import numpy as np

from snake3d.config import Snake3DConfig, observation_dim, stage_overrides
from snake3d.env import Snake3DEnv


_WORKER_ENV: Snake3DEnv | None = None
FEATURE_VERSION = "bearing_v1"
_INSTINCT_MUTATION_STD = 0.05


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="stage0")
    parser.add_argument("--prey-type", choices=("apple", "mouse"), default="mouse")
    parser.add_argument("--population", type=int, default=64)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--elite", type=int, default=8)
    parser.add_argument("--episodes-per-genome", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-episode-steps", type=int, default=600)
    parser.add_argument("--mutation-std", type=float, default=0.15)
    parser.add_argument("--random-immigrants", type=int, default=8)
    parser.add_argument("--instinct-fraction", type=float, default=0.25)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--collect-episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--save-dir", type=Path, default=Path("artifacts/evolution_mouse_slim")
    )
    parser.add_argument("--progress-shaping", type=float, default=0.0)
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.population < 4:
        parser.error("--population must be at least 4")
    if args.elite < 1 or args.elite >= args.population:
        parser.error("--elite must be at least 1 and smaller than --population")
    if args.generations < 1:
        parser.error("--generations must be at least 1")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.max_episode_steps < 1:
        parser.error("--max-episode-steps must be at least 1")
    for name in ("episodes_per_genome", "eval_episodes", "collect_episodes"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if not math.isfinite(args.mutation_std) or args.mutation_std < 0.0:
        parser.error("--mutation-std must be a finite non-negative number")
    if args.random_immigrants < 0:
        parser.error("--random-immigrants must be non-negative")
    if (
        not math.isfinite(args.instinct_fraction)
        or args.instinct_fraction < 0.0
        or args.instinct_fraction > 1.0
    ):
        parser.error("--instinct-fraction must be between 0 and 1")


def _prey_delta(observation: np.ndarray, config: Snake3DConfig) -> np.ndarray:
    prey_index = 6 + 2 * (config.n_segments - 1)
    return (observation[prey_index : prey_index + 2] - 0.5) * (
        4.0 * config.arena_half_size
    )


def _prey_distance(observation: np.ndarray, config: Snake3DConfig) -> float:
    return float(np.linalg.norm(_prey_delta(observation, config)))


def _policy_features(observation: np.ndarray, config: Snake3DConfig) -> np.ndarray:
    observation = np.asarray(observation, dtype=np.float64)
    dx, dy = _prey_delta(observation, config)
    sin_yaw = 2.0 * float(observation[2]) - 1.0
    cos_yaw = 2.0 * float(observation[3]) - 1.0
    forward = cos_yaw * dx + sin_yaw * dy
    lateral = cos_yaw * dy - sin_yaw * dx
    distance = math.hypot(float(dx), float(dy))
    denominator = distance + 1e-8
    bearing = np.asarray(
        [
            lateral / denominator,
            forward / denominator,
            distance / (2.0 * config.arena_half_size),
        ],
        dtype=np.float64,
    )
    return np.concatenate((observation, bearing))


def _policy_action(
    weights: np.ndarray,
    bias: np.ndarray,
    observation: np.ndarray,
    config: Snake3DConfig,
) -> np.ndarray:
    raw = weights @ _policy_features(observation, config) + bias
    speed = 1.0 / (1.0 + np.exp(-np.clip(raw[1], -60.0, 60.0)))
    return np.asarray([np.tanh(raw[0]), speed], dtype=np.float32)


def _run_episode(
    env: Snake3DEnv,
    weights: np.ndarray,
    bias: np.ndarray,
    seed: int,
) -> tuple[float, int, int, int]:
    """返回 (适应度, 捕获数, 首次捕获步数, 碰撞次数)；没抓到时首次捕获记为整局步数。"""
    observation, _ = env.reset(seed=seed)
    initial_distance = _prey_distance(observation, env.config)

    while True:
        action = _policy_action(weights, bias, observation, env.config)
        observation, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break

    final_distance = _prey_distance(observation, env.config)
    captures = int(info["captures"])
    steps = int(info["steps"])
    capture_steps = list(info["capture_steps"])
    first_capture = int(capture_steps[0]) if capture_steps else steps
    collisions = int(info["collisions"])
    # 时间 + 碰撞双重惩罚：同样抓到 1 只，快且不撞墙的个体必须更优。
    fitness = (
        20.0 * captures
        + 0.02 * (initial_distance - final_distance)
        - 0.005 * steps
        - 0.05 * collisions
    )
    if not math.isfinite(fitness):
        raise RuntimeError(f"non-finite fitness for seed {seed}")
    return float(fitness), captures, first_capture, collisions


def _initialize_worker(config: Snake3DConfig) -> None:
    global _WORKER_ENV
    _WORKER_ENV = Snake3DEnv(config)


def _evaluate_genome(
    task: tuple[np.ndarray, np.ndarray, list[int]],
) -> list[tuple[float, int, int, int]]:
    if _WORKER_ENV is None:
        raise RuntimeError("worker environment has not been initialized")
    weights, bias, seeds = task
    return [_run_episode(_WORKER_ENV, weights, bias, seed) for seed in seeds]


def _random_genome(
    rng: np.random.Generator, feature_dim: int
) -> tuple[np.ndarray, np.ndarray]:
    return (
        rng.normal(0.0, 0.5, size=(2, feature_dim)),
        rng.normal(0.0, 0.5, size=2),
    )


def _instinct_genome(obs_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """解析构造的「追食本能」：朝猎物方位转向 + 全速前进。"""
    weights = np.zeros((2, obs_dim + 3), dtype=np.float64)
    weights[0, obs_dim] = 4.0  # bearing 的横向分量 → 转向
    bias = np.asarray([0.0, 2.0], dtype=np.float64)
    return weights, bias


def _initial_population(
    rng: np.random.Generator,
    population_size: int,
    obs_dim: int,
    instinct_fraction: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    instinct_count = int(population_size * instinct_fraction)
    base_weights, base_bias = _instinct_genome(obs_dim)
    population: list[tuple[np.ndarray, np.ndarray]] = []
    for index in range(population_size):
        if index < instinct_count:
            population.append(
                (
                    base_weights
                    + rng.normal(0.0, _INSTINCT_MUTATION_STD, base_weights.shape),
                    base_bias
                    + rng.normal(0.0, _INSTINCT_MUTATION_STD, base_bias.shape),
                )
            )
        else:
            population.append(_random_genome(rng, obs_dim + 3))
    return population


def load_genome(
    path: str | Path, config: Snake3DConfig | None = None
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as genome:
        required = {"weights", "bias", "obs_dim", "n_segments", "feature_version", "feature_dim"}
        missing = sorted(required.difference(genome.files))
        if missing:
            raise ValueError(f"incompatible genome; missing fields: {', '.join(missing)}")
        if str(genome["feature_version"].item()) != FEATURE_VERSION:
            raise ValueError("incompatible genome feature version")
        obs_dim = int(genome["obs_dim"].item())
        feature_dim = int(genome["feature_dim"].item())
        if obs_dim < 1 or feature_dim != obs_dim + 3:
            raise ValueError("incompatible genome feature dimensions")
        if config is not None and (
            obs_dim != observation_dim(config)
            or int(genome["n_segments"].item()) != config.n_segments
        ):
            raise ValueError(
                "genome is incompatible with the environment configuration: "
                f"genome obs_dim={obs_dim}, expected {observation_dim(config)}. "
                "Genomes saved before 2026-11-22 used the removed zone/physiology "
                "observation; re-run `python -m snake3d.evolve` to regenerate it."
            )
        weights = np.array(genome["weights"], dtype=np.float64, copy=True)
        bias = np.array(genome["bias"], dtype=np.float64, copy=True)
    if weights.shape != (2, feature_dim) or bias.shape != (2,):
        raise ValueError(
            "incompatible genome parameter shapes: expected 2 actions "
            "[turn, speed]. Old genomes carry a third 'rest' action; regenerate "
            "with `python -m snake3d.evolve`."
        )
    if not np.all(np.isfinite(weights)) or not np.all(np.isfinite(bias)):
        raise ValueError("genome parameters must be finite")
    return weights, bias


def _next_population(
    rng: np.random.Generator,
    population: list[tuple[np.ndarray, np.ndarray]],
    fitness: np.ndarray,
    elite_count: int,
    mutation_std: float,
    random_immigrants: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    elite_indices = np.argsort(-fitness, kind="stable")[:elite_count]
    elites = [
        (population[index][0].copy(), population[index][1].copy())
        for index in elite_indices
    ]
    next_population = list(elites)
    remaining = len(population) - elite_count
    immigrant_count = min(random_immigrants, remaining)
    mutant_count = remaining - immigrant_count

    for _ in range(mutant_count):
        parent_weights, parent_bias = elites[int(rng.integers(len(elites)))]
        next_population.append(
            (
                parent_weights + rng.normal(0.0, mutation_std, parent_weights.shape),
                parent_bias + rng.normal(0.0, mutation_std, parent_bias.shape),
            )
        )

    feature_dim = population[0][0].shape[1]
    for _ in range(immigrant_count):
        next_population.append(_random_genome(rng, feature_dim))
    return next_population


def _atomic_savez(path: Path, **values: object) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as temporary_file:
            np.savez(temporary_file, **values)
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def _atomic_write_json(path: Path, value: object) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as temporary_file:
            json.dump(value, temporary_file, indent=2, allow_nan=False)
            temporary_file.write("\n")
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def _collect_replay(
    config: Snake3DConfig,
    weights: np.ndarray,
    bias: np.ndarray,
    seeds: list[int],
) -> dict[str, np.ndarray]:
    env = Snake3DEnv(config)
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    next_observations: list[np.ndarray] = []
    rewards: list[float] = []
    terminateds: list[bool] = []
    truncateds: list[bool] = []
    captures: list[int] = []
    capture_offset = 0

    try:
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            episode_observations: list[np.ndarray] = []
            episode_actions: list[np.ndarray] = []
            episode_next_observations: list[np.ndarray] = []
            episode_rewards: list[float] = []
            episode_terminateds: list[bool] = []
            episode_truncateds: list[bool] = []
            episode_captures: list[int] = []

            while True:
                action = _policy_action(weights, bias, observation, config)
                next_observation, reward, terminated, truncated, info = env.step(action)
                episode_observations.append(observation.copy())
                episode_actions.append(action)
                episode_next_observations.append(next_observation.copy())
                episode_rewards.append(float(reward))
                episode_terminateds.append(bool(terminated))
                episode_truncateds.append(bool(truncated))
                episode_captures.append(int(info["captures"]))
                observation = next_observation
                if terminated or truncated:
                    break

            episode_capture_count = int(info["captures"])
            if episode_capture_count < 1:
                continue
            observations.extend(episode_observations)
            actions.extend(episode_actions)
            next_observations.extend(episode_next_observations)
            rewards.extend(episode_rewards)
            terminateds.extend(episode_terminateds)
            truncateds.extend(episode_truncateds)
            captures.extend(capture_offset + count for count in episode_captures)
            capture_offset += episode_capture_count
    finally:
        env.close()

    obs_dim = observation_dim(config)
    return {
        "observations": (
            np.asarray(observations, dtype=np.float32)
            if observations
            else np.empty((0, obs_dim), dtype=np.float32)
        ),
        "actions": (
            np.asarray(actions, dtype=np.float32)
            if actions
            else np.empty((0, 2), dtype=np.float32)
        ),
        "next_observations": (
            np.asarray(next_observations, dtype=np.float32)
            if next_observations
            else np.empty((0, obs_dim), dtype=np.float32)
        ),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "terminateds": np.asarray(terminateds, dtype=np.bool_),
        "truncateds": np.asarray(truncateds, dtype=np.bool_),
        "captures": np.asarray(captures, dtype=np.int64),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    try:
        overrides = stage_overrides(args.stage)
    except ValueError as exc:
        parser.error(str(exc))

    config = Snake3DConfig(
        **overrides,
        max_episode_steps=args.max_episode_steps,
        progress_shaping=args.progress_shaping,
        prey_type=args.prey_type,
    )
    obs_dim = observation_dim(config)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    population = _initial_population(
        rng, args.population, obs_dim, args.instinct_fraction
    )
    generation_records: list[dict[str, float | int]] = []
    best_weights, best_bias = population[0]
    best_fitness = -math.inf

    context = mp.get_context("spawn")
    with context.Pool(
        processes=args.workers,
        initializer=_initialize_worker,
        initargs=(config,),
    ) as pool:
        for generation in range(args.generations):
            seeds = [
                args.seed + generation * 10000 + episode
                for episode in range(args.episodes_per_genome)
            ]
            results = pool.map(
                _evaluate_genome,
                [(weights, bias, seeds) for weights, bias in population],
            )
            fitness = np.asarray(
                [np.mean([episode[0] for episode in genome]) for genome in results],
                dtype=np.float64,
            )
            best_index = int(np.argmax(fitness))
            best_weights, best_bias = population[best_index]
            best_fitness = float(fitness[best_index])

            eval_seeds = [
                args.seed + 900000 + generation * 100 + episode
                for episode in range(args.eval_episodes)
            ]
            evaluation = pool.map(
                _evaluate_genome,
                [(best_weights, best_bias, eval_seeds)],
            )[0]
            eval_captures = np.asarray(
                [episode[1] for episode in evaluation], dtype=np.float64
            )
            eval_first = np.asarray(
                [episode[2] for episode in evaluation], dtype=np.float64
            )
            eval_collisions = np.asarray(
                [episode[3] for episode in evaluation], dtype=np.float64
            )
            record = {
                "generation": generation,
                "best_fitness": best_fitness,
                "mean_fitness": float(np.mean(fitness)),
                "eval_success_rate": float(np.mean(eval_captures > 0)),
                "eval_mean_captures": float(np.mean(eval_captures)),
                "eval_mean_first_capture_steps": float(np.mean(eval_first)),
                "eval_mean_collisions": float(np.mean(eval_collisions)),
            }
            generation_records.append(record)

            _atomic_savez(
                args.save_dir / "best_genome.npz",
                weights=best_weights,
                bias=best_bias,
                feature_version=FEATURE_VERSION,
                feature_dim=obs_dim + 3,
                obs_dim=obs_dim,
                n_segments=config.n_segments,
                stage=args.stage,
                prey_type=config.prey_type,
                generation=generation,
                best_fitness=best_fitness,
            )
            _atomic_write_json(
                args.save_dir / "evolution_metrics.json",
                {
                    "stage": args.stage,
                    "prey_type": config.prey_type,
                    "seed": args.seed,
                    "generations": generation_records,
                },
            )
            print(
                f"generation={generation} best_fitness={best_fitness:.6f} "
                f"mean_fitness={record['mean_fitness']:.6f} "
                f"eval_success_rate={record['eval_success_rate']:.3f} "
                f"eval_mean_captures={record['eval_mean_captures']:.3f} "
                f"first_capture_steps={record['eval_mean_first_capture_steps']:.1f} "
                f"collisions={record['eval_mean_collisions']:.1f}",
                flush=True,
            )

            if generation + 1 < args.generations:
                population = _next_population(
                    rng,
                    population,
                    fitness,
                    args.elite,
                    args.mutation_std,
                    args.random_immigrants,
                )

    replay = _collect_replay(
        config,
        best_weights,
        best_bias,
        [args.seed + 1000000 + episode for episode in range(args.collect_episodes)],
    )
    _atomic_savez(args.save_dir / "successful_replay.npz", **replay)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())