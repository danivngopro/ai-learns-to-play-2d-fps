from __future__ import annotations

import math

import numpy as np

from src.arena.geometry import distance, segment_intersects_rect
from src.arena.mapgen import ArenaMap
from src.arena.types import Vec2


def raycast_walls(
    arena_map: ArenaMap,
    origin: Vec2,
    angle: float,
    max_distance: float,
    step: float = 2.0,
) -> float:
    dx = math.cos(angle)
    dy = math.sin(angle)
    travelled = 0.0
    while travelled <= max_distance:
        point = Vec2(origin.x + dx * travelled, origin.y + dy * travelled)
        if any(rect.contains_point(point) for rect in arena_map.colliders):
            return travelled
        travelled += step
    return max_distance


def has_line_of_sight(
    arena_map: ArenaMap,
    start: Vec2,
    end: Vec2,
    max_distance: float,
) -> bool:
    if distance(start, end) > max_distance:
        return False
    return not any(segment_intersects_rect(start, end, rect) for rect in arena_map.colliders)


def build_observation(simulation: object, agent_id: str) -> np.ndarray:
    agent = simulation.agents[agent_id]
    config = simulation.config
    origin = Vec2(agent.x, agent.y)
    values: list[float] = []

    for index in range(config.ray_count):
        angle = agent.angle + (2.0 * math.pi * index / config.ray_count)
        values.append(raycast_walls(simulation.map, origin, angle, config.ray_distance) / config.ray_distance)

    visible_count = 0
    nearest_enemy = 1.0
    for other_id, other in simulation.agents.items():
        if other_id == agent_id:
            continue
        other_pos = Vec2(other.x, other.y)
        if has_line_of_sight(simulation.map, origin, other_pos, config.ray_distance):
            visible_count += 1
            nearest_enemy = min(nearest_enemy, distance(origin, other_pos) / config.ray_distance)

    values.extend(
        [
            agent.health / config.max_health,
            max(0.0, agent.shoot_timer / config.shoot_cooldown),
            min(1.0, visible_count / max(1, config.agent_count - 1)),
            nearest_enemy,
            simulation.scoreboard[agent_id].kills / 10.0,
            simulation.scoreboard[agent_id].deaths / 10.0,
            simulation.scoreboard[agent_id].assists / 10.0,
            0.0,
        ]
    )
    return np.asarray(values, dtype=np.float32)
