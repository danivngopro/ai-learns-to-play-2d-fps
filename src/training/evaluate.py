from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.envs.arena_env import ArenaParallelEnv
from src.training.checkpoint import load_checkpoint
from src.training.policy import ActorCriticPolicy


def evaluate(checkpoint: str | Path, episodes: int = 20, render: bool = False) -> dict[str, float]:
    data = load_checkpoint(checkpoint)
    metadata = data["metadata"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = ArenaParallelEnv(agent_count=metadata["agent_count"], seed=metadata["map_seed"])
    model = ActorCriticPolicy(metadata["observation_dim"], metadata["action_dim"]).to(device)
    model.load_state_dict(data["model_state_dict"])
    model.eval()
    total_reward = 0.0

    for _ in range(episodes):
        observations, _ = env.reset(seed=metadata["map_seed"])
        for _ in range(300):
            actions = {
                agent_id: model.greedy_action(observation, device)
                for agent_id, observation in observations.items()
            }
            observations, rewards, _, truncations, _ = env.step(actions)
            total_reward += sum(rewards.values())
            if render:
                print({agent: env.simulation.scoreboard[agent] for agent in env.agents})
            if any(truncations.values()):
                break

    return {"episodes": float(episodes), "average_team_reward": total_reward / max(1, episodes)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    print(evaluate(args.checkpoint, args.episodes, args.render))


if __name__ == "__main__":
    main()
