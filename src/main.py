"""
Main entry point for the Frozen Lake Q-learning project.

Runs the *full dual-environment pipeline*: for both the slippery and the
non-slippery Frozen Lake environments it
  1. trains a Q-learning agent (20,000 episodes by default),
  2. saves the trained Q-table to its own pickle file,
  3. saves a learning-curve figure,
  4. saves a success-rate figure,
  5. saves a Q-table heatmap depiction,
  6. animates the trained agent in a live Gymnasium window.

Running this produces, per environment: one Q-table, two diagrams (learning
curve + success rate) and one Q-table depiction, for a total of two pickles,
four diagrams, two depictions, and two animations.
"""

import sys
import os

# Force UTF-8 stdout/stderr so Unicode symbols (arrows, ×, etc.) print
# correctly on Windows consoles that default to cp1252.
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except (AttributeError, ValueError):
    pass

# Make both the project root (so 'src' package imports work) and the src
# directory itself (so the inner modules' flat imports like
# 'from config import ...' resolve) importable.
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SRC_DIR) if os.path.basename(_SRC_DIR) == 'src' else _SRC_DIR
for _p in (_ROOT_DIR, _SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.train import train
from src.utils import make_env, compute_success_rate
from src.animate import animate_agent
from src.plot_results import plot_learning_curve, plot_success_rate
from src.visulize_policy import plot_q_table, visualise_policy, print_q_table
from config import (EPISODES, TEST_EPISODES, OUTPUT_DIR,
                    Q_TABLE_SLIPPERY_PATH, Q_TABLE_NON_SLIPPERY_PATH,
                    LEARNING_CURVE_SLIPPERY_PATH,
                    LEARNING_CURVE_NON_SLIPPERY_PATH,
                    SUCCESS_RATE_SLIPPERY_PATH,
                    SUCCESS_RATE_NON_SLIPPERY_PATH,
                    Q_TABLE_FIG_SLIPPERY_PATH,
                    Q_TABLE_FIG_NON_SLIPPERY_PATH)


# Per-environment configuration: everything needed for one pipeline run.
ENV_PIPELINES = [
    {
        'is_slippery': True,
        'label': 'slippery',
        'q_table_path': Q_TABLE_SLIPPERY_PATH,
        'learning_curve_path': LEARNING_CURVE_SLIPPERY_PATH,
        'success_rate_path': SUCCESS_RATE_SLIPPERY_PATH,
        'q_table_fig_path': Q_TABLE_FIG_SLIPPERY_PATH,
    },
    {
        'is_slippery': False,
        'label': 'non-slippery',
        'q_table_path': Q_TABLE_NON_SLIPPERY_PATH,
        'learning_curve_path': LEARNING_CURVE_NON_SLIPPERY_PATH,
        'success_rate_path': SUCCESS_RATE_NON_SLIPPERY_PATH,
        'q_table_fig_path': Q_TABLE_FIG_NON_SLIPPERY_PATH,
    },
]


def run_pipeline(cfg, episodes=None, animate=True):
    """
    Train, save, plot, depict, and (optionally) animate one environment.

    Args:
        cfg (dict): per-environment configuration (see ENV_PIPELINES).
        episodes (int): number of training episodes (default: config.EPISODES).
        animate (bool): whether to launch the live animation window.

    Returns:
        QLearningAgent: the trained agent for this environment.
    """
    if episodes is None:
        episodes = EPISODES

    label = cfg['label']
    title_label = label.capitalize()

    print("\n" + "=" * 60)
    print(f"PIPELINE: {title_label} environment (is_slippery={cfg['is_slippery']})")
    print("=" * 60)

    # ---- 1. Train ---------------------------------------------------------
    print(f"\n[1/5] Training for {episodes} episodes ({label})...")
    env = make_env(is_slippery=cfg['is_slippery'])
    agent, rewards, success_rates = train(
        env=env,
        episodes=episodes,
        verbose=True,
        save_path=cfg['q_table_path'],
    )
    # Note: train() closes the env it was given.

    # ---- 2. Evaluate final success rate -----------------------------------
    eval_env = make_env(is_slippery=cfg['is_slippery'])
    final_success_rate = compute_success_rate(agent, eval_env, TEST_EPISODES)
    eval_env.close()
    print(f"\nFinal success rate over {TEST_EPISODES} test episodes: "
          f"{final_success_rate:.3f}")

    # ---- 3. Learning curve + success rate figures -------------------------
    print(f"\n[2/5] Saving learning-curve figure ({label})...")
    plot_learning_curve(rewards, cfg['learning_curve_path'],
                        title=f'Learning Curve ({title_label})')
    print(f"\n[3/5] Saving success-rate figure ({label})...")
    plot_success_rate(success_rates, cfg['success_rate_path'],
                      title=f'Success Rate ({title_label})')

    # ---- 4. Q-table depiction --------------------------------------------
    print(f"\n[4/5] Saving Q-table depiction ({label})...")
    plot_q_table(agent, cfg['q_table_fig_path'],
                 title=f'Learned Q-table ({title_label})')

    # Also print the policy + Q-table to the console for quick inspection.
    visualise_policy(agent)
    print_q_table(agent)

    # ---- 5. Animate -------------------------------------------------------
    if animate:
        print(f"\n[5/5] Animating trained agent ({label})...")
        print(f"(Loading Q-table from '{cfg['q_table_path']}'. "
              "Close the window to continue.)\n")
        anim_env = make_env(is_slippery=cfg['is_slippery'], render_mode='human')
        animate_agent(agent=agent, env=anim_env)
        anim_env.close()

    return agent


def main():
    """
    Run the full pipeline for both the slippery and non-slippery environments.
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Train, plot, depict, and animate both Frozen Lake environments")
    parser.add_argument('--episodes', type=int, default=EPISODES,
                        help="Number of training episodes per environment "
                             "(default: %(default)s)")
    parser.add_argument('--skip-animation', action='store_true',
                        help="Skip the live animation windows (useful for "
                             "headless / background runs). Training, plotting, "
                             "and depiction still run.")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Frozen Lake Q-learning — dual-environment pipeline")
    print(f"Episodes per environment: {args.episodes}")
    print(f"Animate: {not args.skip_animation}")
    print(f"Artifacts will be written to: {os.path.abspath(OUTPUT_DIR)}")

    for cfg in ENV_PIPELINES:
        run_pipeline(cfg, episodes=args.episodes,
                     animate=not args.skip_animation)

    print("\n" + "=" * 60)
    print("All done! Generated artifacts:")
    for cfg in ENV_PIPELINES:
        print(f"  - {cfg['label']}:")
        print(f"      Q-table      : {cfg['q_table_path']}")
        print(f"      Learning cur.: {cfg['learning_curve_path']}")
        print(f"      Success rate : {cfg['success_rate_path']}")
        print(f"      Q-table fig  : {cfg['q_table_fig_path']}")
    print("=" * 60)


if __name__ == "__main__":
    main()