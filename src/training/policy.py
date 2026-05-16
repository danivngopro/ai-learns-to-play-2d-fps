from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


class ActorCriticPolicy(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.net(observations)
        return self.actor(features), self.critic(features).squeeze(-1)

    @torch.no_grad()
    def act(self, observation: np.ndarray, device: torch.device) -> tuple[int, float, float]:
        obs = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
        logits, value = self(obs)
        distribution = Categorical(logits=logits)
        action = distribution.sample()
        return int(action.item()), float(distribution.log_prob(action).item()), float(value.item())

    @torch.no_grad()
    def greedy_action(self, observation: np.ndarray, device: torch.device) -> int:
        obs = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
        logits, _ = self(obs)
        return int(torch.argmax(logits, dim=-1).item())


@dataclass(frozen=True)
class Transition:
    observation: np.ndarray
    action: int
    log_prob: float
    reward: float
    value: float
