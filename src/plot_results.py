import matplotlib.pyplot as plt
from train import train
from utils import make_env, compute_success_rate
from config import EPISODES, TEST_EPISODES

def plot_learning_curve(rewards, success_rates, window=100):
    """
    Plot the learning curve: total reward per episode and success rate over episodes.

    Args:
        rewards (list): total reward per episode.
        success_rates (list): list of (episode, success_rate) tuples.
        window (int): window size for moving average smoothing.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    # Plot raw rewards
    ax1.plot(rewards, alpha=0.4, color='blue', label='Raw reward')
    # Plot moving average
    if len(rewards) >= window:
        moving_avg = [
            sum(rewards[i - window:i]) / window
            for i in range(window, len(rewards))
        ]
        ax1.plot(range(window, len(rewards)), moving_avg,
                 color='red', linewidth=2, label=f'{window}-episode MA')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward (steps to goal)')
    ax1.set_title('Learning Curve – Frozen Lake')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot success rate
    if success_rates:
        episodes, rates = zip(*success_rates)
        ax2.plot(episodes, rates, 'o-', color='green', markersize=4)
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Success Rate')
        ax2.set_title(f'Success Rate (evaluated every {success_rates[0][0]} episodes)')
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig('learning_curve.png', dpi=150)
    plt.show()


if __name__ == "__main__":
    print("Training agent and generating learning curve...")
    agent, rewards, success_rates = train(verbose=True)
    print(f"Final success rate: {success_rates[-1][1]:.3f}")

    print("Plotting results...")
    plot_learning_curve(rewards, success_rates)

    # Also print the learned Q-table
    print("\nLearned Q-table (16 states × 4 actions):")
    print("Actions: L=0, D=1, R=2, U=3")
    print(agent.q_table.round(3))