import math

from src.arena.config import ArenaConfig
from src.arena.geometry import Rect
from src.arena.mapgen import ArenaMap
from src.arena.sensors import has_line_of_sight, raycast_walls
from src.arena.types import Vec2


def test_raycast_reports_distance_to_wall():
    arena_map = ArenaMap(
        size=200,
        wall_thickness=20,
        walls=[Rect(0, 0, 20, 200), Rect(180, 0, 20, 200)],
        obstacles=[],
        spawn_points=[Vec2(60, 100)],
    )

    distance = raycast_walls(arena_map, Vec2(60, 100), 0, max_distance=200)

    assert 119 <= distance <= 121


def test_line_of_sight_is_blocked_by_wall():
    arena_map = ArenaMap(
        size=200,
        wall_thickness=20,
        walls=[],
        obstacles=[Rect(95, 50, 10, 100)],
        spawn_points=[],
    )

    assert not has_line_of_sight(
        arena_map,
        Vec2(50, 100),
        Vec2(150, 100),
        max_distance=200,
    )
    assert has_line_of_sight(
        arena_map,
        Vec2(50, 25),
        Vec2(150, 25),
        max_distance=200,
    )
