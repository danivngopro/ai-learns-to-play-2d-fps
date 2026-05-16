from pathlib import Path

import torch

from src.training.checkpoint import load_checkpoint
from src.training.train import train


def test_training_saves_and_resumes_checkpoint(tmp_path: Path):
    save_dir = tmp_path / "run"

    first = train(timesteps=8, save_dir=save_dir, agent_count=2, seed=1)
    assert (save_dir / "latest.pt").exists()
    assert (save_dir / "metadata.json").exists()
    assert first.global_step == 8

    resumed = train(timesteps=5, resume_from=save_dir / "latest.pt", save_dir=save_dir)
    checkpoint = load_checkpoint(save_dir / "latest.pt")

    assert resumed.global_step == 13
    assert checkpoint["global_step"] == 13


def test_checkpoint_contains_torch_policy_and_optimizer_state(tmp_path: Path):
    save_dir = tmp_path / "torch_run"

    train(timesteps=4, save_dir=save_dir, agent_count=2, seed=1)
    checkpoint = load_checkpoint(save_dir / "latest.pt")

    assert checkpoint["trainer"] == "torch_ppo_shared_policy_v1"
    assert isinstance(checkpoint["model_state_dict"], dict)
    assert isinstance(checkpoint["optimizer_state_dict"], dict)
    assert checkpoint["metadata"]["observation_dim"] > 0
    assert checkpoint["metadata"]["action_dim"] > 0

    # Proves the file is compatible with the PyTorch object model, not only pickle.
    assert all(isinstance(value, torch.Tensor) for value in checkpoint["model_state_dict"].values())
