"""从真实 Snake3D 环境经验监督训练单步世界模型。"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import Snake3DConfig
from .env import Snake3DEnv
from .torch_models import EVENT_NAMES, SnakeWorldModel


def _collect_experience(
    config: Snake3DConfig,
    steps: int,
    seed: int,
) -> dict[str, np.ndarray]:
    observations = []
    actions = []
    next_observations = []
    rewards = []
    terminations = []
    events = []

    env = Snake3DEnv(config)
    try:
        env.action_space.seed(seed)
        observation, _ = env.reset(seed=seed)
        previous_captures = 0

        for _ in range(steps):
            action = env.action_space.sample()
            next_observation, reward, terminated, truncated, info = env.step(action)
            captures = int(info["captures"])

            observations.append(observation)
            actions.append(action)
            next_observations.append(next_observation)
            rewards.append(reward)
            terminations.append(terminated)
            events.append(
                np.asarray(
                    [
                        captures > previous_captures,
                        info["collision"],
                        truncated,
                    ],
                    dtype=np.float32,
                )
            )

            if terminated or truncated:
                observation, _ = env.reset()
                previous_captures = 0
            else:
                observation = next_observation
                previous_captures = captures
    finally:
        env.close()

    return {
        "observation": np.stack(observations).astype(np.float32, copy=False),
        "action": np.stack(actions).astype(np.float32, copy=False),
        "next_observation": np.stack(next_observations).astype(
            np.float32, copy=False
        ),
        "reward": np.asarray(rewards, dtype=np.float32),
        "termination": np.asarray(terminations, dtype=np.float32),
        "events": np.stack(events).astype(np.float32, copy=False),
    }


def _batch_loss(
    model: SnakeWorldModel,
    batch: dict[str, torch.Tensor],
    indices: torch.Tensor,
) -> torch.Tensor:
    predictions = model(batch["observation"][indices], batch["action"][indices])
    observation_loss = F.mse_loss(
        predictions["next_observation"], batch["next_observation"][indices]
    )
    reward_loss = F.mse_loss(predictions["reward"], batch["reward"][indices])
    termination_loss = F.binary_cross_entropy_with_logits(
        predictions["termination_logits"], batch["termination"][indices]
    )
    event_loss = F.binary_cross_entropy_with_logits(
        predictions["event_logits"], batch["events"][indices]
    )
    return observation_loss + reward_loss + termination_loss + event_loss


def _train_epoch(
    model: SnakeWorldModel,
    batch: dict[str, torch.Tensor],
    indices: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    generator: torch.Generator,
) -> float:
    model.train()
    total_loss = 0.0
    permutation = torch.randperm(indices.numel(), generator=generator).to(
        indices.device
    )
    shuffled_indices = indices[permutation]

    for batch_indices in shuffled_indices.split(batch_size):
        optimizer.zero_grad(set_to_none=True)
        loss = _batch_loss(model, batch, batch_indices)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach()) * batch_indices.numel()

    return total_loss / indices.numel()


def _validation_loss(
    model: SnakeWorldModel,
    batch: dict[str, torch.Tensor],
    indices: torch.Tensor,
    batch_size: int,
) -> float:
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch_indices in indices.split(batch_size):
            loss = _batch_loss(model, batch, batch_indices)
            total_loss += float(loss) * batch_indices.numel()
    return total_loss / indices.numel()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10_000, help="真实环境采样步数")
    parser.add_argument("--epochs", type=int, default=10, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--validation-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None, help="例如 cpu 或 cuda")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("world_model.pt"),
        help="输出 PyTorch 检查点路径",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("--steps must be at least 2")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.latent_dim < 1 or args.hidden_dim < 1:
        parser.error("--latent-dim and --hidden-dim must be positive")
    if not 0 < args.validation_split < 1:
        parser.error("--validation-split must be between 0 and 1")
    if args.seed < 0:
        parser.error("--seed must be non-negative")

    torch.manual_seed(args.seed)
    device = torch.device(
        args.device if args.device is not None else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    )
    config = Snake3DConfig()
    experience = _collect_experience(config, args.steps, args.seed)
    batch = {
        name: torch.from_numpy(values).to(device)
        for name, values in experience.items()
    }

    split_generator = torch.Generator().manual_seed(args.seed + 1)
    shuffled = torch.randperm(args.steps, generator=split_generator)
    validation_size = max(1, int(args.steps * args.validation_split))
    validation_indices = shuffled[:validation_size].to(device)
    train_indices = shuffled[validation_size:].to(device)
    if train_indices.numel() == 0:
        parser.error("training split is empty; increase --steps or lower --validation-split")

    model = SnakeWorldModel(config, args.latent_dim, args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    shuffle_generator = torch.Generator().manual_seed(args.seed + 2)
    validation_loss = float("nan")

    for epoch in range(1, args.epochs + 1):
        train_loss = _train_epoch(
            model,
            batch,
            train_indices,
            optimizer,
            args.batch_size,
            shuffle_generator,
        )
        validation_loss = _validation_loss(
            model, batch, validation_indices, args.batch_size
        )
        print(
            f"epoch={epoch}/{args.epochs} "
            f"train_loss={train_loss:.6f} "
            f"validation_loss={validation_loss:.6f}",
            flush=True,
        )

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": asdict(config),
            "observation_dim": model.observation_dim,
            "action_dim": model.action_dim,
            "latent_dim": model.latent_dim,
            "hidden_dim": model.hidden_dim,
            "event_names": EVENT_NAMES,
            "epochs": args.epochs,
            "environment_steps": args.steps,
            "validation_loss": validation_loss,
        },
        args.checkpoint,
    )
    print(
        f"saved_checkpoint={args.checkpoint} "
        f"validation_loss={validation_loss:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()