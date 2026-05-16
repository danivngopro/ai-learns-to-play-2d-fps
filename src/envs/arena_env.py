from __future__ import annotations

import numpy as np
from gymnasium import spaces
from pettingzoo.utils.env import ParallelEnv

from src.arena.config import ArenaConfig
from src.arena.simulation import ArenaSimulation
from src.arena.types import Action


class _CallableSpaceLookup(dict):
    def __init__(self, spaces_by_agent: dict[str, spaces.Space], default_agent: str):
        super().__init__(spaces_by_agent)
        self._default_agent = default_agent

    def __call__(self, agent: str) -> spaces.Space:
        return self[agent]

    @property
    def shape(self) -> tuple[int, ...] | None:
        return getattr(self[self._default_agent], "shape", None)

    @property
    def n(self) -> int | None:
        return getattr(self[self._default_agent], "n", None)


class ArenaParallelEnv(ParallelEnv):
    metadata = {"name": "arena_parallel_v0", "render_modes": ["human", None]}

    def __init__(self, agent_count: int = 4, seed: int = 1, render_mode: str | None = None):
        self.config = ArenaConfig(agent_count=agent_count, seed=seed)
        self.render_mode = render_mode
        self.possible_agents = [f"agent_{index}" for index in range(agent_count)]
        self.agents = self.possible_agents[:]
        self.simulation = ArenaSimulation(self.config)
        obs_len = len(next(iter(self.simulation.observations().values())))
        self.observation_spaces = {
            agent: spaces.Box(low=0.0, high=1.0, shape=(obs_len,), dtype=np.float32)
            for agent in self.possible_agents
        }
        self.action_spaces = {
            agent: spaces.Discrete(len(Action)) for agent in self.possible_agents
        }
        # Compatibility for current tests/callers while still supporting PettingZoo's
        # observation_space(agent) and action_space(agent) call style.
        self.observation_space = _CallableSpaceLookup(self.observation_spaces, self.possible_agents[0])
        self.action_space = _CallableSpaceLookup(self.action_spaces, self.possible_agents[0])

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.config = ArenaConfig(agent_count=self.config.agent_count, seed=seed)
        self.simulation = ArenaSimulation(self.config)
        self.agents = self.possible_agents[:]
        observations = self.simulation.observations()
        infos = {agent: {} for agent in self.agents}
        return observations, infos

    def step(self, actions: dict[str, int | Action]):
        rewards = self.simulation.step(actions)
        observations = self.simulation.observations()
        truncated = self.simulation.step_count >= self.config.max_steps
        terminations = {agent: False for agent in self.agents}
        truncations = {agent: truncated for agent in self.agents}
        infos = {agent: {"score": self.simulation.scoreboard[agent]} for agent in self.agents}
        return observations, rewards, terminations, truncations, infos

    def render(self):
        return self.simulation
