"""
Main entry point for the Frozen Lake Q-learning project.
Runs training, plots the learning curve, evaluates success rate,
and visualises the learned policy and Q-table.
"""

import sys
import os

# Force UTF-8 stdout/stderr so Unicode symbols (arrows, x, -) print
# correctly on Windows consoles that default to cp1252.
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except (AttributeError, ValueError):
    pass

# Add both the project root (so 'src' package imports work) and the src
# directory itself (so the inner modules' flat imports like
# 'from config import ...' resolve).
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SRC_DIR) if os.path.basename(_SRC_DIR) == 'src' else _SRC_DIR
for _p in (_ROOT_DIR, _SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Now import modules
import matplotlib.pyplot as plt
from src.train import train
from src.utils import make_env, compute_success_rate
from src.animate import animate_agent
from src.agent import QLearningAgent
from config import N_STATES, N_ACTIONS, TEST_EPISODES, Q_TABLE_PATH

# Action symbols for policy visualisation
ACTION_SYMBOLS = ['\u2190', '\u2193', '\u2192', '\u2191']

# Grid layout (4x4) from Frozen Lake
GRID_LAYOUT = [
    ['S', 'F', 'F', 'F'],
    ['F', 'H', 'F', 'H'],
    ['F', 'F', 'F', 'H'],
    ['H', 'F', 'F', 'G']
]


def plot_learning_curve(rewards, success_rates, window=100):
    """
    Plot the learning curve (total reward per episode) and success rates.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    # Plot raw rewards with moving average
    ax1.plot(rewards, alpha=0.4, color='blue', label='Raw reward')
    if len(rewards) >= window:
        moving_avg = [
            sum(rewards[i - window:i]) / window
            for i in range(window, len(rewards))
        ]
        ax1.plot(range(window, len(rewards)), moving_avg,
                 color='red', linewidth=2, label=f'{window}-episode MA')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward')
    ax1.set_title('Learning Curve - Frozen Lake')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot success rate
    if success_rates:
        episodes, rates = zip(*success_rates)
        ax2.plot(episodes, rates, 'o-', color='green', markersize=4)
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Success Rate')
        ax2.set_title('Success Rate (evaluated every 500 episodes)')
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig('learning_curve.png', dpi=150)
    print("\nLearning curve saved as 'learning_curve.png'")
    plt.show()


def print_policy(agent):
    """
    Print the greedy policy on a 4x4 grid with arrows.
    """
    policy = agent.get_policy()

    print("\n" + "=" * 50)
    print("OPTIMAL POLICY (GREEDY ACTIONS)")
    print("← = Left, ↓ = Down, → = Right, ↑ = Up")
    print("H = Hole, G = Goal, * = Start\n")

    for row in range(4):
        line = ""
        for col in range(4):
            state = row * 4 + col
            cell_type = GRID_LAYOUT[row][col]

            if cell_type == 'H':
                line += "  H  "
            elif cell_type == 'G':
                line += "  G  "
            elif cell_type == 'S':
                action = policy[state]
                line += f" {ACTION_SYMBOLS[action]}* "
            else:  # F
                action = policy[state]
                line += f"  {ACTION_SYMBOLS[action]}  "

            if col < 3:
                line += " "
        print(line)
        if row < 3:
            print()
    print("=" * 50)


def print_q_table(agent):
    """
    Print the Q-table in a readable format.
    """
    print("\n" + "=" * 50)
    print("LEARNED Q-TABLE (16 states x 4 actions)")
    print("Actions: L(0), D(1), R(2), U(3)\n")

    for state in range(N_STATES):
        row = state // 4
        col = state % 4
        cell_type = GRID_LAYOUT[row][col]
        q_vals = agent.q_table[state].round(3)

        # Mark terminal states
        if cell_type == 'H' or cell_type == 'G':
            print(f"State {state:2d} ({cell_type}): {q_vals}  <- terminal")
        else:
            best = agent.get_policy()[state]
            print(f"State {state:2d} ({cell_type}): {q_vals}  -> best: {ACTION_SYMBOLS[best]}")
    print("=" * 50)


def main():
    """
    Run full pipeline: train, evaluate, plot, visualise.
    """
    print("Starting training on Frozen Lake...")

    # Train the agent
    agent, rewards, success_rates = train(verbose=True)

    # Evaluate final success rate on a fresh environment
    env = make_env()
    final_success_rate = compute_success_rate(agent, env, TEST_EPISODES)
    env.close()

    print(f"\nFinal success rate over {TEST_EPISODES} test episodes: {final_success_rate:.3f}")

    # Plot learning curve
    plot_learning_curve(rewards, success_rates)

    # Visualise policy and Q-table
    print_policy(agent)
    print_q_table(agent)

    # Animate the agent by loading the just-saved Q-table from disk,
    # demonstrating that the pickle round-trips correctly.
    print(f"\nStarting animation (loading Q-table from '{Q_TABLE_PATH}')...")
    print("(Close the animation window to finish.)\n")
    animate_agent(load_path=Q_TABLE_PATH)

    print("All done! Check 'learning_curve.png' for the plot.")


if __name__ == "__main__":
    main()