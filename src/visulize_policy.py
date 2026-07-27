import matplotlib

matplotlib.use('Agg')  # non-interactive so figures save without a window

import matplotlib.pyplot as plt
import numpy as np
from agent import QLearningAgent
from utils import make_env
from config import N_STATES, N_ACTIONS
from plot_results import save_figure

# Action symbols (L=left, D=down, R=right, U=up)
ACTION_SYMBOLS = ['←', '↓', '→', '↑']

# Grid layout for 4x4 (from the environment's map)
# S = 0, F = safe, H = hole, G = goal
GRID_LAYOUT = [
    ['S', 'F', 'F', 'F'],
    ['F', 'H', 'F', 'H'],
    ['F', 'F', 'F', 'H'],
    ['H', 'F', 'F', 'G']
]

def load_trained_agent(agent):
    """
    Load a trained agent (you can also load from a file).
    For demonstration, we assume the agent is passed in.
    """
    return agent


def visualise_policy(agent):
    """
    Print the greedy policy on a 4x4 grid with arrows and symbols.
    """
    policy = agent.get_policy()

    print("\nOptimal Policy (Greedy Actions):")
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


def print_q_table(agent):
    """
    Print the Q-table in a readable format with action labels.
    """
    print("\nQ-table (16 states × 4 actions):")
    print("States 0-15 correspond to the grid layout above.")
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
            best = np.argmax(q_vals)
            print(f"State {state:2d} ({cell_type}): {q_vals}  -> best: {ACTION_SYMBOLS[best]}")


def plot_q_table(agent, save_path, title='Learned Q-table', show=False,
                 cmap='viridis'):
    """
    Depict the learned Q-table as an annotated heatmap and save it.

    Each row is a state (0..15), each column an action (L, D, R, U). The
    best (greedy) action per state is highlighted with a marker, and every
    cell is annotated with its rounded Q-value.

    Args:
        agent (QLearningAgent): the trained agent whose Q-table is depicted.
        save_path (str): path to save the PNG figure.
        title (str): figure title.
        show (bool): if True, call plt.show() (blocks until closed).
        cmap (str): matplotlib colormap for the heatmap.

    Returns:
        str: the path the figure was saved to.
    """
    q = np.array(agent.q_table)
    policy = np.argmax(q, axis=1)

    fig, ax = plt.subplots(figsize=(6, 9))
    im = ax.imshow(q, aspect='auto', cmap=cmap)

    action_labels = ['L', 'D', 'R', 'U']
    ax.set_xticks(range(N_ACTIONS))
    ax.set_xticklabels(action_labels)
    ax.set_yticks(range(N_STATES))
    ax.set_yticklabels([f'{i}' for i in range(N_STATES)])
    ax.set_xlabel('Action')
    ax.set_ylabel('State')
    ax.set_title(title)

    # Annotate every cell with its value; mark the greedy action in bold red.
    vmax = float(q.max()) if q.max() != 0 else 1.0
    for state in range(N_STATES):
        for action in range(N_ACTIONS):
            value = q[state, action]
            row = state // 4
            col = state % 4
            cell_type = GRID_LAYOUT[row][col]
            # Choose text colour for contrast against the colormap.
            text_colour = 'white' if value < vmax * 0.6 else 'black'
            marker = ''
            if action == policy[state] and cell_type not in ('H', 'G'):
                marker = ' *'
            ax.text(action, state, f'{value:.2f}{marker}',
                    ha='center', va='center', color=text_colour,
                    fontsize=8,
                    fontweight='bold' if marker else 'normal')

    fig.colorbar(im, ax=ax, label='Q-value')
    plt.tight_layout()
    save_figure(fig, save_path)
    if show:
        plt.show()
    plt.close(fig)
    return save_path


if __name__ == "__main__":
    # This script assumes you have a trained agent.
    # For demonstration, we create a placeholder agent and load a pre-trained Q-table.
    # In practice, you would load from a file or run training first.

    print("Loading trained agent (placeholder)...")
    # For a real use case, you would:
    # agent = load_trained_agent(agent)
    # Here we create a random agent for demonstration:
    agent = QLearningAgent(n_states=N_STATES, n_actions=N_ACTIONS)
    # Simulate a learned Q-table (for visualisation purposes only)
    # In reality, you would load from training

    print("\nVisualising policy and Q-table...")
    visualise_policy(agent)
    print_q_table(agent)