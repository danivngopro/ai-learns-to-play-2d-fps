from src.arena.types import Action
from src.envs.arena_env import ArenaParallelEnv


def test_parallel_env_reset_and_step_shapes():
    env = ArenaParallelEnv(agent_count=4, seed=1)
    observations, infos = env.reset(seed=1)

    assert set(observations) == {"agent_0", "agent_1", "agent_2", "agent_3"}
    assert set(infos) == set(observations)
    assert env.observation_space.shape[0] == len(next(iter(observations.values())))
    assert env.action_space.n == len(Action)

    actions = {agent: Action.STOP for agent in observations}
    observations, rewards, terminations, truncations, infos = env.step(actions)

    assert set(rewards) == set(observations)
    assert all(isinstance(value, float) for value in rewards.values())
    assert all(value is False for value in terminations.values())
    assert all(value is False for value in truncations.values())


def test_env_uses_installed_pettingzoo_and_gymnasium_interfaces():
    from gymnasium import spaces
    from pettingzoo.utils.env import ParallelEnv

    env = ArenaParallelEnv(agent_count=2, seed=1)

    assert isinstance(env, ParallelEnv)
    assert isinstance(env.observation_space("agent_0"), spaces.Box)
    assert isinstance(env.action_space("agent_0"), spaces.Discrete)
    assert env.observation_spaces["agent_0"].shape == env.observation_space("agent_1").shape
    assert env.action_spaces["agent_0"].n == len(Action)
