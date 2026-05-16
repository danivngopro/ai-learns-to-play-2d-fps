from __future__ import annotations

from dataclasses import dataclass
from random import Random

from src.arena.config import ArenaConfig
from src.arena.geometry import Rect
from src.arena.types import Vec2


@dataclass(frozen=True)
class ArenaMap:
    size: int
    wall_thickness: int
    walls: list[Rect]
    obstacles: list[Rect]
    spawn_points: list[Vec2]

    @property
    def outer_walls(self) -> list[Rect]:
        t = self.wall_thickness
        return [
            wall
            for wall in self.walls
            if wall.x <= 0 or wall.y <= 0 or wall.right >= self.size or wall.bottom >= self.size
            if wall.width == t or wall.height == t
        ][:4]

    @property
    def colliders(self) -> list[Rect]:
        return self.walls + self.obstacles

    def is_walkable_circle(self, point: Vec2, radius: float) -> bool:
        if point.x - radius < 0 or point.y - radius < 0:
            return False
        if point.x + radius > self.size or point.y + radius > self.size:
            return False
        return not any(rect.intersects_circle(point, radius) for rect in self.colliders)


def generate_map(config: ArenaConfig) -> ArenaMap:
    rng = Random(config.seed)
    s = config.size
    t = config.wall_thickness
    c = s / 2

    walls = [
        Rect(0, 0, s, t),
        Rect(0, s - t, s, t),
        Rect(0, 0, t, s),
        Rect(s - t, 0, t, s),
    ]

    # Room dividers with centered doors, deterministic but scaled to arena size.
    door = s * 0.16
    walls.extend(
        [
            Rect(c - t / 2, t, t, c - door / 2 - t),
            Rect(c - t / 2, c + door / 2, t, s - c - door / 2 - t),
            Rect(t, c - t / 2, c - door / 2 - t, t),
            Rect(c + door / 2, c - t / 2, s - c - door / 2 - t, t),
        ]
    )

    obstacle_size = max(34, int(s * 0.08))
    obstacles = [
        Rect(s * 0.20, s * 0.20, obstacle_size, obstacle_size),
        Rect(s * 0.70, s * 0.18, obstacle_size * 0.8, obstacle_size * 1.4),
        Rect(s * 0.18, s * 0.70, obstacle_size * 1.4, obstacle_size * 0.8),
        Rect(s * 0.68, s * 0.68, obstacle_size, obstacle_size),
    ]
    for _ in range(2):
        w = rng.randint(int(s * 0.05), int(s * 0.10))
        h = rng.randint(int(s * 0.05), int(s * 0.10))
        x = rng.randint(int(s * 0.28), int(s * 0.62))
        y = rng.randint(int(s * 0.28), int(s * 0.62))
        obstacles.append(Rect(x, y, w, h))

    margin = t + config.agent_radius + 20
    spawn_points = [
        Vec2(margin, margin),
        Vec2(s - margin, s - margin),
        Vec2(s - margin, margin),
        Vec2(margin, s - margin),
        Vec2(c - 70, c - 70),
        Vec2(c + 70, c + 70),
    ]

    arena_map = ArenaMap(s, t, walls, obstacles, spawn_points)
    safe_spawns = [
        point for point in spawn_points if arena_map.is_walkable_circle(point, config.agent_radius)
    ]
    return ArenaMap(s, t, walls, obstacles, safe_spawns)
