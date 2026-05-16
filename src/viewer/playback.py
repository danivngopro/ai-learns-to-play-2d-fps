from __future__ import annotations

import argparse
import math

from src.arena.config import ArenaConfig
from src.arena.simulation import ArenaSimulation
from src.arena.types import Action


def run(agents: int = 4, seed: int = 1) -> None:
    try:
        import pygame
    except ImportError as exc:
        raise SystemExit("pygame is not installed. Run: python -m pip install .[viewer]") from exc

    sim = ArenaSimulation(ArenaConfig(agent_count=agents, seed=seed))
    pygame.init()
    screen = pygame.display.set_mode((sim.config.size, sim.config.size))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 18)
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        actions = {
            agent_id: Action((sim.step_count + index) % len(Action))
            for index, agent_id in enumerate(sim.agents)
        }
        sim.step(actions)

        screen.fill((28, 30, 34))
        for rect in sim.map.colliders:
            pygame.draw.rect(screen, (95, 98, 105), pygame.Rect(rect.x, rect.y, rect.width, rect.height))
        for bullet in sim.bullets:
            pygame.draw.circle(screen, (255, 220, 80), (int(bullet.x), int(bullet.y)), 3)
        for agent_id, agent in sim.agents.items():
            color = (80, 180, 255) if agent_id == "agent_0" else (240, 95, 95)
            pygame.draw.circle(screen, color, (int(agent.x), int(agent.y)), int(sim.config.agent_radius))
            nose = (
                int(agent.x + math.cos(agent.angle) * 18),
                int(agent.y + math.sin(agent.angle) * 18),
            )
            pygame.draw.line(screen, (255, 255, 255), (int(agent.x), int(agent.y)), nose, 2)
        y = 8
        for agent_id, score in sim.scoreboard.items():
            text = font.render(f"{agent_id} K/D/A {score.kills}/{score.deaths}/{score.assists}", True, (230, 230, 230))
            screen.blit(text, (8, y))
            y += 20
        pygame.display.flip()
        clock.tick(30)

    pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    run(args.agents, args.seed)


if __name__ == "__main__":
    main()
