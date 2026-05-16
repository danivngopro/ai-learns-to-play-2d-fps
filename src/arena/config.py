from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ArenaConfig:
    size: int = 800
    seed: int = 1
    agent_count: int = 4
    wall_thickness: int = 24
    agent_radius: float = 12.0
    agent_speed: float = 120.0
    turn_speed: float = 3.6
    bullet_speed: float = 420.0
    bullet_radius: float = 3.0
    bullet_damage: int = 34
    max_health: int = 100
    shoot_cooldown: float = 0.35
    dt: float = 1.0 / 30.0
    max_steps: int = 1800
    ray_count: int = 16
    ray_distance: float = 260.0
    observation_version: int = 1
