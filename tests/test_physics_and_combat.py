import math

from src.arena.config import ArenaConfig
from src.arena.simulation import ArenaSimulation
from src.arena.types import Action


def test_agent_cannot_move_through_wall():
    sim = ArenaSimulation(ArenaConfig(size=400, seed=1, agent_count=2))
    agent = sim.agents["agent_0"]
    agent.x = 25
    agent.y = 200
    agent.angle = math.pi

    sim.step({"agent_0": Action.MOVE_FORWARD, "agent_1": Action.STOP})

    assert agent.x >= sim.config.agent_radius + sim.map.wall_thickness


def test_bullet_stops_when_it_hits_wall():
    sim = ArenaSimulation(ArenaConfig(size=400, seed=1, agent_count=2))
    shooter = sim.agents["agent_0"]
    shooter.x = 60
    shooter.y = 60
    shooter.angle = math.pi

    sim.step({"agent_0": Action.SHOOT, "agent_1": Action.STOP})
    assert len(sim.bullets) == 1

    for _ in range(20):
        sim.step({"agent_0": Action.STOP, "agent_1": Action.STOP})

    assert sim.bullets == []


def test_shooting_visible_agent_applies_damage_and_score():
    sim = ArenaSimulation(ArenaConfig(size=400, seed=1, agent_count=2))
    shooter = sim.agents["agent_0"]
    target = sim.agents["agent_1"]
    shooter.x = 60
    shooter.y = 56
    shooter.angle = 0
    target.x = 115
    target.y = 56
    target.health = sim.config.bullet_damage

    sim.step({"agent_0": Action.SHOOT, "agent_1": Action.STOP})
    for _ in range(10):
        sim.step({"agent_0": Action.STOP, "agent_1": Action.STOP})

    assert sim.scoreboard["agent_0"].kills == 1
    assert sim.scoreboard["agent_1"].deaths == 1
    assert target.health == sim.config.max_health
