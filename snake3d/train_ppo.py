"""Train a Stable-Baselines3 PPO policy on the low-dimensional CatMouse3D state."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from snake3d.config import CatMouseConfig, stage_overrides
from snake3d.env import CatMouseEnv
from snake3d.evolve import config_kwargs, rule_summary


def _build_parser() -> argparse.ArgumentParser:
    defaults = CatMouseConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-timesteps", type=int, default=100_000)
    parser.add_argument("--save-path", type=Path, default=Path("artifacts/ppo_catmouse.zip"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", help="PyTorch device, for example cpu, cuda, or auto")
    parser.add_argument("--n-segments", type=int, default=defaults.n_segments)
    # 一局的步数（0.1 s/步），默认与环境一致：240 步 = 24 秒，抓到 +1、超时 -1。
    parser.add_argument("--max-episode-steps", type=int, default=defaults.max_episode_steps)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--verbose", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--stage", choices=("stage0", "full"), default="full")
    parser.add_argument("--prey-type", choices=("apple", "mouse"), default="mouse")
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--eval-freq", type=int, default=10_000, help="Training steps between evaluations; 0 disables evaluation")
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--target-success-rate", type=float, default=None)
    parser.add_argument("--run-name", default=None, help="Display name; defaults to the selected stage")
    parser.add_argument("--progress-shaping", type=float, default=defaults.progress_shaping)
    parser.add_argument("--map", default=defaults.map_name)
    parser.add_argument("--cat-speed", type=float, default=None)
    parser.add_argument("--cat-speed-range", type=float, nargs=2, default=None,
                        metavar=("LOW", "HIGH"))
    parser.add_argument("--mouse-speed-range", type=float, nargs=2, default=None,
                        metavar=("LOW", "HIGH"))
    return parser


def _make_env(config: CatMouseConfig, seed: int):
    def _init() -> CatMouseEnv:
        env = CatMouseEnv(config=config)
        try:
            env.reset(seed=seed)
        except Exception:
            env.close()
            raise
        return env

    return _init


def _write_metrics(path: Path, metrics: dict) -> None:
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class EvaluationCallback(BaseCallback):
    def __init__(
        self,
        eval_env: CatMouseEnv,
        eval_freq: int,
        eval_episodes: int,
        target_success_rate: float | None,
        best_path: Path,
        metrics_path: Path,
        stage: str,
        seed: int,
        run_name: str,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.target_success_rate = target_success_rate
        self.best_path = best_path
        self.metrics_path = metrics_path
        self.run_name = run_name
        self.next_eval_at = eval_freq
        self.best_success_rate = float("-inf")
        self.consecutive_target_evaluations = 0
        self.metrics = {
            "stage": stage,
            "prey_type": eval_env.config.prey_type,
            "seed": seed,
            "progress_shaping": float(eval_env.config.progress_shaping),
            "rules": rule_summary(eval_env.config),
            "evaluations": [],
            "stopped_early": False,
        }

    def _on_step(self) -> bool:
        if self.num_timesteps < self.next_eval_at:
            return True
        while self.next_eval_at <= self.num_timesteps:
            self.next_eval_at += self.eval_freq
        self._evaluate()
        return not self.metrics["stopped_early"]

    def _evaluate(self) -> None:
        success_count = 0
        total_captures = 0
        total_episode_length = 0
        total_reward = 0.0
        first_capture_steps = []

        for _ in range(self.eval_episodes):
            obs, reset_info = self.eval_env.reset()
            captures = int(reset_info.get("captures", 0))
            episode_length = 0
            episode_reward = 0.0
            while True:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = self.eval_env.step(action)
                captures = int(info.get("captures", captures))
                episode_reward += float(reward)
                episode_length += 1
                if terminated or truncated:
                    break

            capture_steps = list(info.get("capture_steps", []))
            first_capture_steps.append(
                capture_steps[0] if capture_steps else episode_length
            )
            success_count += int(captures >= 1)
            total_captures += captures
            total_episode_length += episode_length
            total_reward += episode_reward

        # 回合制下「这局抓到过」= 猫胜，所以 success_rate 就是胜率。
        success_rate = success_count / self.eval_episodes
        evaluation = {
            "timesteps": int(self.num_timesteps),
            "success_rate": float(success_rate),
            "win_rate": float(success_rate),
            "mean_captures": float(total_captures / self.eval_episodes),
            "mean_episode_length": float(total_episode_length / self.eval_episodes),
            "mean_first_capture_steps": float(
                sum(first_capture_steps) / self.eval_episodes
            ),
            "mean_reward": float(total_reward / self.eval_episodes),
        }
        self.metrics["evaluations"].append(evaluation)

        if success_rate > self.best_success_rate:
            self.best_success_rate = success_rate
            self.model.save(self.best_path)

        if self.target_success_rate is not None:
            if success_rate >= self.target_success_rate:
                self.consecutive_target_evaluations += 1
            else:
                self.consecutive_target_evaluations = 0
            if self.consecutive_target_evaluations >= 2:
                self.metrics["stopped_early"] = True

        _write_metrics(self.metrics_path, self.metrics)
        if self.verbose:
            print(
                f"[{self.run_name}] evaluation at {self.num_timesteps} steps: "
                f"win_rate={success_rate:.3f}, mean_captures={evaluation['mean_captures']:.3f}"
            )


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.total_timesteps < 1:
        parser.error("--total-timesteps must be positive")
    if args.n_envs < 1:
        parser.error("--n-envs must be positive")
    if args.eval_freq < 0:
        parser.error("--eval-freq must be non-negative")
    if args.eval_episodes < 1:
        parser.error("--eval-episodes must be positive")
    if args.target_success_rate is not None and not 0.0 <= args.target_success_rate <= 1.0:
        parser.error("--target-success-rate must be between 0 and 1")
    if not math.isfinite(args.progress_shaping) or args.progress_shaping < 0.0:
        parser.error("--progress-shaping must be a finite non-negative number")
    if args.run_name is None:
        args.run_name = args.stage

    save_path = args.save_path
    if save_path.suffix != ".zip":
        save_path = Path(f"{save_path}.zip")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    best_path = save_path.with_name(f"{save_path.stem}_best.zip")
    metrics_path = save_path.with_name(f"{save_path.stem}_metrics.json")

    try:
        config = CatMouseConfig(
            n_segments=args.n_segments,
            max_episode_steps=args.max_episode_steps,
            progress_shaping=args.progress_shaping,
            prey_type=args.prey_type,
            **stage_overrides(args.stage),
            **config_kwargs(args),
        )
    except ValueError as exc:
        parser.error(str(exc))
    env = None
    eval_env = None
    try:
        if args.n_envs == 1:
            env = _make_env(config, args.seed)()
        else:
            env = SubprocVecEnv([_make_env(config, args.seed + rank) for rank in range(args.n_envs)])

        callback = None
        metrics = {
            "stage": args.stage,
            "prey_type": args.prey_type,
            "seed": args.seed,
            "progress_shaping": float(args.progress_shaping),
            "rules": rule_summary(config),
            "evaluations": [],
            "stopped_early": False,
        }
        if args.eval_freq > 0:
            eval_env = CatMouseEnv(config=config)
            eval_env.reset(seed=args.seed + 1000)
            callback = EvaluationCallback(
                eval_env=eval_env,
                eval_freq=args.eval_freq,
                eval_episodes=args.eval_episodes,
                target_success_rate=args.target_success_rate,
                best_path=best_path,
                metrics_path=metrics_path,
                stage=args.stage,
                seed=args.seed,
                run_name=args.run_name,
                verbose=args.verbose,
            )

        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            ent_coef=args.ent_coef,
            vf_coef=args.vf_coef,
            max_grad_norm=args.max_grad_norm,
            seed=args.seed,
            device=args.device,
            verbose=args.verbose,
        )
        model.learn(total_timesteps=args.total_timesteps, callback=callback)
        model.save(save_path)
        if callback is not None:
            metrics = callback.metrics
        _write_metrics(metrics_path, metrics)
        print(f"PPO run {args.run_name!r} model saved to {save_path.resolve()}")
    finally:
        try:
            if eval_env is not None:
                eval_env.close()
        finally:
            if env is not None:
                env.close()


if __name__ == "__main__":
    main()