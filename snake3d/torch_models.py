"""动作条件的隐空间单步世界模型（纯追捕版）。"""

from __future__ import annotations

import torch
from torch import nn

from .config import Snake3DConfig, observation_dim

EVENT_NAMES = ("capture", "collision", "truncated")


class SnakeWorldModel(nn.Module):
    """编码当前观测，并以 [转向, 速度] 动作驱动 GRU 预测下一步环境状态。"""

    def __init__(
        self,
        config: Snake3DConfig | None = None,
        latent_dim: int = 128,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        if latent_dim < 1 or hidden_dim < 1:
            raise ValueError("latent_dim and hidden_dim must be positive")

        self.config = config if config is not None else Snake3DConfig()
        self.observation_dim = observation_dim(self.config)
        self.action_dim = 2
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.event_names = EVENT_NAMES

        self.encoder = nn.Sequential(
            nn.Linear(self.observation_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.ELU(),
        )
        self.dynamics = nn.GRUCell(self.action_dim, latent_dim)
        self.observation_head = nn.Linear(latent_dim, self.observation_dim)
        self.reward_head = nn.Linear(latent_dim, 1)
        self.termination_head = nn.Linear(latent_dim, 1)
        self.event_head = nn.Linear(latent_dim, len(EVENT_NAMES))

    def forward(
        self,
        observation: torch.Tensor,
        action: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """预测一个 batch；终止和事件输出未经激活的 logits。"""
        if observation.ndim != 2 or observation.shape[1] != self.observation_dim:
            raise ValueError(
                f"observation must have shape (batch, {self.observation_dim})"
            )
        if (
            action.ndim != 2
            or action.shape[0] != observation.shape[0]
            or action.shape[1] != self.action_dim
        ):
            raise ValueError(
                f"action must have shape (batch, {self.action_dim})"
            )

        latent = self.encoder(observation)
        next_latent = self.dynamics(action, latent)
        return {
            "next_observation": self.observation_head(next_latent),
            "reward": self.reward_head(next_latent).squeeze(-1),
            "termination_logits": self.termination_head(next_latent).squeeze(-1),
            "event_logits": self.event_head(next_latent),
        }
