from __future__ import annotations

import math
from dataclasses import dataclass

from src.arena.config import ArenaConfig
from src.arena.geometry import segment_point_distance
from src.arena.mapgen import generate_map
from src.arena.sensors import build_observation
from src.arena.types import Action, Vec2


@dataclass
class AgentState:
    id: str
    x: float
    y: float
    angle: float
    health: int
    alive: bool = True
    shoot_timer: float = 0.0
    last_damage_by: str | None = None


@dataclass
class Bullet:
    x: float
    y: float
    angle: float
    owner_id: str
    ttl: float = 1.25


@dataclass
class Score:
    kills: int = 0
    deaths: int = 0
    assists: int = 0


class ArenaSimulation:
    def __init__(self, config: ArenaConfig | None = None):
        self.config = config or ArenaConfig()
        self.map = generate_map(self.config)
        self.step_count = 0
        self.bullets: list[Bullet] = []
        self.scoreboard = {
            f"agent_{index}": Score() for index in range(self.config.agent_count)
        }
        self.agents = self._spawn_agents()
        self.last_rewards = {agent_id: 0.0 for agent_id in self.agents}

    def _spawn_agents(self) -> dict[str, AgentState]:
        agents: dict[str, AgentState] = {}
        for index in range(self.config.agent_count):
            point = self.map.spawn_points[index % len(self.map.spawn_points)]
            agents[f"agent_{index}"] = AgentState(
                id=f"agent_{index}",
                x=point.x,
                y=point.y,
                angle=(2.0 * math.pi * index) / max(1, self.config.agent_count),
                health=self.config.max_health,
            )
        return agents

    def observations(self) -> dict[str, object]:
        return {agent_id: build_observation(self, agent_id) for agent_id in self.agents}

    def step(self, actions: dict[str, int | Action]) -> dict[str, float]:
        self.step_count += 1
        rewards = {agent_id: 0.01 for agent_id in self.agents}

        for agent_id, agent in self.agents.items():
            agent.shoot_timer = max(0.0, agent.shoot_timer - self.config.dt)
            action = Action(actions.get(agent_id, Action.STOP))
            self._apply_action(agent, action)

        self._step_bullets(rewards)
        self.last_rewards = rewards
        return rewards

    def _apply_action(self, agent: AgentState, action: Action) -> None:
        if action == Action.TURN_LEFT:
            agent.angle -= self.config.turn_speed * self.config.dt
        elif action == Action.TURN_RIGHT:
            agent.angle += self.config.turn_speed * self.config.dt
        elif action in {Action.MOVE_FORWARD, Action.MOVE_BACKWARD, Action.STRAFE_LEFT, Action.STRAFE_RIGHT}:
            self._move_agent(agent, action)
        elif action == Action.SHOOT and agent.shoot_timer <= 0.0:
            self.bullets.append(Bullet(agent.x, agent.y, agent.angle, agent.id))
            agent.shoot_timer = self.config.shoot_cooldown

    def _move_agent(self, agent: AgentState, action: Action) -> None:
        self._resolve_agent_position(agent)
        angle = agent.angle
        if action == Action.MOVE_BACKWARD:
            angle += math.pi
        elif action == Action.STRAFE_LEFT:
            angle -= math.pi / 2.0
        elif action == Action.STRAFE_RIGHT:
            angle += math.pi / 2.0

        distance = self.config.agent_speed * self.config.dt
        proposed = Vec2(agent.x + math.cos(angle) * distance, agent.y + math.sin(angle) * distance)
        if self.map.is_walkable_circle(proposed, self.config.agent_radius):
            agent.x = proposed.x
            agent.y = proposed.y
        else:
            self._resolve_agent_position(agent)

    def _resolve_agent_position(self, agent: AgentState) -> None:
        radius = self.config.agent_radius
        minimum = self.map.wall_thickness + radius
        maximum = self.map.size - self.map.wall_thickness - radius
        agent.x = min(max(agent.x, minimum), maximum)
        agent.y = min(max(agent.y, minimum), maximum)

    def _step_bullets(self, rewards: dict[str, float]) -> None:
        next_bullets: list[Bullet] = []
        for bullet in self.bullets:
            start = Vec2(bullet.x, bullet.y)
            end = Vec2(
                bullet.x + math.cos(bullet.angle) * self.config.bullet_speed * self.config.dt,
                bullet.y + math.sin(bullet.angle) * self.config.bullet_speed * self.config.dt,
            )
            bullet.x = end.x
            bullet.y = end.y
            bullet.ttl -= self.config.dt

            if not self.map.is_walkable_circle(end, self.config.bullet_radius):
                continue

            hit_agent = self._find_bullet_hit(start, end, bullet.owner_id)
            if hit_agent is not None:
                self._damage_agent(hit_agent, bullet.owner_id, rewards)
                continue

            if bullet.ttl > 0.0:
                next_bullets.append(bullet)
        self.bullets = next_bullets

    def _find_bullet_hit(self, start: Vec2, end: Vec2, owner_id: str) -> AgentState | None:
        for agent_id, agent in self.agents.items():
            if agent_id == owner_id:
                continue
            if segment_point_distance(start, end, Vec2(agent.x, agent.y)) <= self.config.agent_radius:
                return agent
        return None

    def _damage_agent(self, target: AgentState, attacker_id: str, rewards: dict[str, float]) -> None:
        target.health -= self.config.bullet_damage
        target.last_damage_by = attacker_id
        rewards[attacker_id] += 0.25
        rewards[target.id] -= 0.15

        if target.health <= 0:
            self.scoreboard[attacker_id].kills += 1
            self.scoreboard[target.id].deaths += 1
            rewards[attacker_id] += 2.0
            rewards[target.id] -= 1.0
            self._respawn(target)

    def _respawn(self, agent: AgentState) -> None:
        index = int(agent.id.split("_")[1])
        point = self.map.spawn_points[index % len(self.map.spawn_points)]
        agent.x = point.x
        agent.y = point.y
        agent.health = self.config.max_health
        agent.alive = True
        agent.shoot_timer = self.config.shoot_cooldown
