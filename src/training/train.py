from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from src.envs.arena_env import ArenaParallelEnv
from src.training.checkpoint import load_checkpoint, save_checkpoint, save_metadata
from src.training.policy import ActorCriticPolicy, Transition


TRAINER_NAME = "torch_ppo_shared_policy_v1"


@dataclass(frozen=True)
class TrainResult:
    global_step: int
    checkpoint_path: Path


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_model(obs_dim: int, action_dim: int, device: torch.device) -> ActorCriticPolicy:
    return ActorCriticPolicy(obs_dim=obs_dim, action_dim=action_dim).to(device)


def _ppo_update(
    model: ActorCriticPolicy,
    optimizer: torch.optim.Optimizer,
    transitions: list[Transition],
    device: torch.device,
    gamma: float = 0.97,
    clip_epsilon: float = 0.2,
) -> None:
    if not transitions:
        return

    returns: list[float] = []
    running = 0.0
    for transition in reversed(transitions):
        running = transition.reward + gamma * running
        returns.append(running)
    returns.reverse()

    observations = torch.as_tensor(
        np.stack([transition.observation for transition in transitions]),
        dtype=torch.float32,
        device=device,
    )
    actions = torch.as_tensor([transition.action for transition in transitions], dtype=torch.long, device=device)
    old_log_probs = torch.as_tensor(
        [transition.log_prob for transition in transitions],
        dtype=torch.float32,
        device=device,
    )
    old_values = torch.as_tensor([transition.value for transition in transitions], dtype=torch.float32, device=device)
    returns_tensor = torch.as_tensor(returns, dtype=torch.float32, device=device)
    advantages = returns_tensor - old_values
    if advantages.numel() > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

    for _ in range(2):
        logits, values = model(observations)
        distribution = Categorical(logits=logits)
        new_log_probs = distribution.log_prob(actions)
        ratio = torch.exp(new_log_probs - old_log_probs)
        unclipped = ratio * advantages
        clipped = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages
        policy_loss = -torch.min(unclipped, clipped).mean()
        value_loss = torch.nn.functional.mse_loss(values, returns_tensor)
        entropy_loss = -distribution.entropy().mean()
        loss = policy_loss + 0.5 * value_loss + 0.01 * entropy_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()


def train(
    timesteps: int = 1000,
    save_dir: str | Path = "runs/base_v1",
    agent_count: int | None = None,
    seed: int | None = None,
    resume_from: str | Path | None = None,
    rollout_steps: int = 64,
) -> TrainResult:
    save_dir = Path(save_dir)
    checkpoint = load_checkpoint(resume_from) if resume_from is not None else None
    if checkpoint is not None:
        saved_metadata = checkpoint["metadata"]
        agent_count = agent_count or int(saved_metadata["agent_count"])
        seed = seed if seed is not None else int(saved_metadata["map_seed"])
    else:
        agent_count = agent_count or 4
        seed = seed if seed is not None else 1

    np.random.seed(seed)
    torch.manual_seed(seed)
    device = _device()

    env = ArenaParallelEnv(agent_count=agent_count, seed=seed)
    observations, _ = env.reset(seed=seed)
    obs_dim = int(env.observation_space.shape[0])
    action_dim = int(env.action_space.n)
    model = _make_model(obs_dim, action_dim, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    global_step = 0

    if checkpoint is not None:
        metadata = checkpoint["metadata"]
        if metadata["observation_dim"] != obs_dim or metadata["action_dim"] != action_dim:
            raise ValueError("Checkpoint observation/action dimensions are incompatible.")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        global_step = int(checkpoint["global_step"])

    rollout: list[Transition] = []
    for _ in range(timesteps):
        actions: dict[str, int] = {}
        per_agent_transition_data: dict[str, tuple[np.ndarray, int, float, float]] = {}
        for agent_id, observation in observations.items():
            action, log_prob, value = model.act(observation, device)
            actions[agent_id] = action
            per_agent_transition_data[agent_id] = (observation.copy(), action, log_prob, value)

        observations, rewards, _, truncations, _ = env.step(actions)
        for agent_id, reward in rewards.items():
            observation, action, log_prob, value = per_agent_transition_data[agent_id]
            rollout.append(
                Transition(
                    observation=observation,
                    action=action,
                    log_prob=log_prob,
                    reward=float(reward),
                    value=value,
                )
            )

        global_step += 1
        if len(rollout) >= rollout_steps * agent_count:
            _ppo_update(model, optimizer, rollout, device)
            rollout.clear()
        if any(truncations.values()):
            observations, _ = env.reset(seed=seed)

    _ppo_update(model, optimizer, rollout, device)

    metadata = {
        "global_step": global_step,
        "agent_count": int(env.config.agent_count),
        "map_seed": int(env.config.seed),
        "observation_version": int(env.config.observation_version),
        "observation_dim": obs_dim,
        "action_dim": action_dim,
        "trainer": TRAINER_NAME,
        "device": str(device),
    }
    checkpoint = {
        "trainer": TRAINER_NAME,
        "global_step": global_step,
        "model_state_dict": model.cpu().state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metadata": metadata,
    }
    latest = save_dir / "latest.pt"
    save_checkpoint(latest, checkpoint)
    save_checkpoint(save_dir / "best.pt", checkpoint)
    save_metadata(save_dir / "metadata.json", metadata)
    return TrainResult(global_step=global_step, checkpoint_path=latest)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", type=int)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--save-dir", type=Path, default=Path("runs/base_v1"))
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    result = train(
        timesteps=args.timesteps,
        save_dir=args.save_dir,
        agent_count=args.agents,
        seed=args.seed,
        resume_from=args.resume_from,
    )
    print(f"saved {result.checkpoint_path} at global_step={result.global_step}")


if __name__ == "__main__":
    main()
