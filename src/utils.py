import numpy as np
from config import ENV_NAME, IS_SLIPPERY

def make_env(is_slippery=None, render_mode=None):
    """
    Create a Frozen Lake environment.

    Args:
        is_slippery (bool): if None, uses the value from config.
        render_mode (str): render mode for gymnasium (e.g. 'human' to
            open a live window, 'rgb_array' to return frames). Defaults
            to None (no rendering).

    Returns:
        gymnasium.Env: the environment.
    """
    import gymnasium as gym
    slippery = is_slippery if is_slippery is not None else IS_SLIPPERY
    return gym.make(ENV_NAME, is_slippery=slippery, render_mode=render_mode)


def test_episode(agent, env, render=False):
    """
    Run a single test episode with greedy actions (no exploration).

    Args:
        agent (QLearningAgent): the trained agent.
        env (gymnasium.Env): the environment.
        render (bool): if True, render the episode (useful for debugging).

    Returns:
        bool: True if the agent reached the goal, False otherwise.
        int: total reward (0 or 1).
    """
    state, _ = env.reset()
    done = False
    truncated = False
    total_reward = 0

    while not done and not truncated:
        action = agent.act(state, explore=False)  # greedy only
        next_state, reward, done, truncated, _ = env.step(action)
        state = next_state
        total_reward += reward

        if render:
            env.render()

    return total_reward == 1, total_reward


def compute_success_rate(agent, env, n_episodes=100):
    """
    Compute the success rate of the agent over multiple test episodes.

    Args:
        agent (QLearningAgent): the trained agent.
        env (gymnasium.Env): the environment.
        n_episodes (int): number of test episodes.

    Returns:
        float: success rate (proportion of episodes reaching the goal).
    """
    successes = 0
    for _ in range(n_episodes):
        success, _ = test_episode(agent, env)
        successes += int(success)
    return successes / n_episodes
