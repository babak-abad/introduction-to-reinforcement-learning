"""
Export trained Q-tables (pickled numpy arrays) to CSV files.

This is a standalone utility — it does not modify any other module.
Run it directly:

    python src/export_csv.py

It reads the two Q-table pickles produced by the training pipeline
(`outputs/q_table_slippery.pkl` and `outputs/q_table_non_slippery.pkl`)
and writes one CSV per environment.

CSV layout (one row per state, one column per action):

    state,L(0),D(1),R(2),U(3)
    0,0.550000,0.497000,...
    1,...
    ...
"""

import csv
import pickle

from config import (OUTPUT_DIR,
                    Q_TABLE_SLIPPERY_PATH,
                    Q_TABLE_NON_SLIPPERY_PATH)

# Action labels for FrozenLake (0=Left, 1=Down, 2=Right, 3=Up)
ACTION_LABELS = ['L(0)', 'D(1)', 'R(2)', 'U(3)']
DECIMALS = 6  # rounding precision for exported values


def load_q_table(path):
    """Load a Q-table (numpy array) from a pickle file."""
    with open(path, 'rb') as f:
        return pickle.load(f)


def export_q_table_to_csv(q_table, csv_path, decimals=DECIMALS):
    """
    Write a Q-table numpy array to a CSV file.

    Args:
        q_table (np.ndarray): shape (n_states, n_actions).
        csv_path (str): destination CSV path.
        decimals (int): number of decimal places to round to.
    """
    n_states, n_actions = q_table.shape

    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        # Header row
        writer.writerow(['state'] + ACTION_LABELS[:n_actions])
        # One row per state
        for state in range(n_states):
            row = [state] + [round(float(v), decimals)
                             for v in q_table[state]]
            writer.writerow(row)

    print(f"CSV saved to '{csv_path}'  ({n_states} states × {n_actions} actions)")


def main():
    """Export both the slippery and non-slippery Q-tables to CSV."""
    jobs = [
        ('slippery', Q_TABLE_SLIPPERY_PATH,
         f'{OUTPUT_DIR}/q_table_slippery.csv'),
        ('non-slippery', Q_TABLE_NON_SLIPPERY_PATH,
         f'{OUTPUT_DIR}/q_table_non_slippery.csv'),
    ]

    print("Exporting Q-tables to CSV...")
    for label, pkl_path, csv_path in jobs:
        try:
            q_table = load_q_table(pkl_path)
        except FileNotFoundError:
            print(f"  [{label}] SKIP — pickle not found: '{pkl_path}'")
            continue
        export_q_table_to_csv(q_table, csv_path)

    print("Done.")


if __name__ == '__main__':
    main()