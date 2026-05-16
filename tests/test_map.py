from src.arena.config import ArenaConfig
from src.arena.mapgen import generate_map


def test_generated_map_is_square_and_enclosed():
    config = ArenaConfig(size=800, seed=1)
    arena_map = generate_map(config)

    assert arena_map.size == 800
    assert len(arena_map.outer_walls) == 4
    assert all(w.width > 0 and w.height > 0 for w in arena_map.outer_walls)


def test_spawn_points_are_not_inside_walls_or_obstacles():
    config = ArenaConfig(size=800, seed=1, agent_count=4)
    arena_map = generate_map(config)

    assert len(arena_map.spawn_points) >= 4
    for spawn in arena_map.spawn_points[:4]:
        assert arena_map.is_walkable_circle(spawn, radius=12)
