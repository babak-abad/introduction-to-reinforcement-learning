"""
Animate a trained Q-learning agent navigating the Frozen Lake.

The trained Q-table is loaded from a pickle file (by default the one
written by train.py / main.py), so this module performs NO training.
"""

import os
import time

from utils import make_env


def animate_agent(agent=None, env=None, load_path=None, fps=None,
                  max_steps=100):
    """
    Play one greedy episode so you can watch the trained agent.

    Args:
        agent (QLearningAgent): the trained agent. If None, the Q-table is
            loaded from `load_path` (default: config.Q_TABLE_PATH).
        env (gymnasium.Env): the environment. If None, one is created in
            `human` render mode so a window pops up.
        load_path (str): path to a pickled Q-table used when `agent` is None.
        fps (float): playback speed in frames per second
            (default: config.ANIMATION_FPS).
        max_steps (int): safety cap to avoid infinite loops.

    Returns:
        bool: True if the agent reached the goal.
    """
    # Lazy imports keep `animate_agent` usable without circular import issues.
    from agent import QLearningAgent
    from config import N_STATES, N_ACTIONS, Q_TABLE_PATH, ANIMATION_FPS

    if fps is None:
        fps = ANIMATION_FPS

    if agent is None:
        path = load_path if load_path is not None else Q_TABLE_PATH
        from train import load_q_table
        q_table = load_q_table(path)
        agent = QLearningAgent(n_states=N_STATES, n_actions=N_ACTIONS)
        agent.q_table = q_table

    close_env_after = False
    if env is None:
        env = make_env(render_mode="human")
        close_env_after = True

    state, _ = env.reset()
    total_reward = 0
    reached_goal = False

    try:
        for step in range(max_steps):
            time.sleep(1.0 / fps)
            action = agent.act(state, explore=False)
            next_state, reward, done, truncated, _ = env.step(action)
            total_reward += reward
            state = next_state

            if done or truncated:
                reached_goal = reward == 1
                break
    finally:
        if close_env_after:
            env.close()

    if reached_goal:
        print(f"Agent reached the goal! (reward = {total_reward})")
    else:
        print(f"Agent did not reach the goal. (reward = {total_reward})")

    return reached_goal


if __name__ == "__main__":
    import argparse
    from config import Q_TABLE_PATH, ANIMATION_FPS, IS_SLIPPERY

    parser = argparse.ArgumentParser(
        description="Animate a trained Frozen Lake agent")
    parser.add_argument('--load', type=str, default=Q_TABLE_PATH,
                        help="Path to the pickled Q-table to animate")
    parser.add_argument('--fps', type=float, default=ANIMATION_FPS,
                        help="Playback frame rate (default: %(default)s)")
    parser.add_argument('--slippery', type=lambda v: v.lower() in ('1', 'true', 'yes'),
                        default=IS_SLIPPERY,
                        help="Whether the ice is slippery (default: config)")
    args = parser.parse_args()

    if not os.path.exists(args.load):
        print(f"No trained Q-table found at '{args.load}'.")
        print("Run `python src/train.py` (or `python src/main.py`) first to train one.")
    else:
        print(f"Loading trained Q-table from '{args.load}'...")
        print(f"Environment: is_slippery={args.slippery}")
        env = make_env(is_slippery=args.slippery, render_mode="human")
        animate_agent(load_path=args.load, env=env, fps=args.fps)
        env.close()
