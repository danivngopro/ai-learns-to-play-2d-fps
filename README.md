# AI Learns to Play 2D Shooter

Python top-down shooter simulation for multi-agent RL experiments.

## Current milestone

- Deterministic square arena with walls, rooms, obstacles, and safe spawns.
- Continuous positions, collision, bullets, health, deaths, respawns, and K/D/A.
- Ray sensor observations for learning.
- PettingZoo parallel environment API with Gymnasium spaces.
- Checkpointable PyTorch shared-policy actor-critic training scaffold with PPO-style clipped updates.
- Optional Pygame viewer.

## Commands

```powershell
python -m pytest -q
python -m src.viewer.playback --agents 4 --seed 1
python -m src.training.train --agents 4 --timesteps 1000 --save-dir runs/base_v1
python -m src.training.evaluate --checkpoint runs/base_v1/latest.pt --episodes 20
python -m src.training.train --resume-from runs/base_v1/latest.pt --timesteps 1000
```

The trainer saves `latest.pt`, `best.pt`, and `metadata.json`. Resuming requires
the observation/action dimensions to match the checkpoint.
