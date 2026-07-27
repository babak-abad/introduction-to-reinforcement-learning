import pickle

from agent import QLearningAgent
from utils import make_env, compute_success_rate
from config import (EPISODES, N_STATES, N_ACTIONS, TEST_EPISODES,
                    Q_TABLE_PATH)


def save_q_table(q_table, path=Q_TABLE_PATH):
    """Save a Q-table (numpy array) to a pickle file."""
    with open(path, 'wb') as f:
        pickle.dump(q_table, f)
    print(f"Q-table saved to '{path}'")


def load_q_table(path=Q_TABLE_PATH):
    """Load a Q-table (numpy array) from a pickle file."""
    with open(path, 'rb') as f:
        q_table = pickle.load(f)
    return q_table


def train(env=None, episodes=None, verbose=True, save_path=None):
    """
    Train a Q-learning agent on the Frozen Lake environment.

    Args:
        env (gymnasium.Env): environment (if None, a new one is created).
        episodes (int): number of training episodes (if None, uses config).
        verbose (bool): whether to print progress.
        save_path (str): path to save the trained Q-table (pickle). If None,
            uses config.Q_TABLE_PATH. Set to a falsy non-None value (e.g. '')
            to skip saving.

    Returns:
        tuple: (trained_agent, list of total rewards, list of success rates)
    """
    if episodes is None:
        episodes = EPISODES

    env = env if env is not None else make_env()

    agent = QLearningAgent(n_states=N_STATES, n_actions=N_ACTIONS)
    rewards_history = []
    success_rates = []

    try:
        for episode in range(episodes):
            state, _ = env.reset()
            done = False
            truncated = False
            total_reward = 0

            while not done and not truncated:
                action = agent.act(state)
                next_state, reward, done, truncated, _ = env.step(action)
                agent.update(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward

            rewards_history.append(total_reward)

            # Decay exploration rate after each episode.
            agent.decay_epsilon()

            # Evaluate every 500 episodes.
            if episode % 500 == 0 and episode > 0:
                success_rate = compute_success_rate(agent, env, TEST_EPISODES)
                success_rates.append((episode, success_rate))
                if verbose:
                    print(f"Episode {episode}: success rate = {success_rate:.3f} "
                          f"(epsilon = {agent.epsilon:.4f})")
    finally:
        env.close()

    # Persist the trained Q-table unless explicitly disabled.
    if save_path is None:
        save_q_table(agent.q_table, Q_TABLE_PATH)
    elif save_path:
        save_q_table(agent.q_table, save_path)

    return agent, rewards_history, success_rates


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train Q-learning on Frozen Lake")
    parser.add_argument('--episodes', type=int, default=EPISODES,
                        help="Number of training episodes")
    parser.add_argument('--out', type=str, default=Q_TABLE_PATH,
                        help="Output pickle path for the Q-table")
    args = parser.parse_args()

    print("Training Q-learning agent on Frozen Lake...")
    try:
        agent, rewards, success_rates = train(
            episodes=args.episodes,
            verbose=True,
            save_path=args.out,
        )
    except Exception as e:
        # If interrupted, still save what we have.
        print(f"Training interrupted: {e}")
        raise
    final = success_rates[-1][1] if success_rates else 0.0
    print(f"Training complete. Final success rate: {final:.3f}")
    print(f"Trained Q-table saved to '{args.out}'")