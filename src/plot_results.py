"""
Plotting helpers for the Frozen Lake Q-learning project.

Provides two independent plotters that each save their own figure:
  * plot_learning_curve – per-episode reward + moving-average smoothing.
  * plot_success_rate    – success-rate trajectory evaluated during training.
"""

import matplotlib

# Use a non-interactive backend by default so figures can be saved without
# opening windows; callers may switch back to an interactive backend if needed.
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import os


def save_figure(fig, save_path):
    """
    Save a matplotlib figure in two formats:
      * PNG with maximum compression (compress_level=9)
      * JPG with quality 20 (small, lossy)

    The file stem of `save_path` is used for both outputs; the extension is
    replaced accordingly. A white face colour is used for the JPG export so
    transparent regions do not render as black (JPEG has no alpha channel).

    Args:
        fig (matplotlib.figure.Figure): the figure to save.
        save_path (str): base path (extension is ignored/overwritten).
    """
    stem, _ = os.path.splitext(save_path)
    png_path = stem + '.png'
    jpg_path = stem + '.jpg'

    # PNG – lossless, max compression.
    fig.savefig(png_path, dpi=150, pil_kwargs={'compress_level': 9})
    print(f"PNG saved to '{png_path}'")

    # JPG – lossy, quality 20.
    fig.savefig(jpg_path, dpi=150, facecolor='white',
                pil_kwargs={'quality': 20, 'optimize': True})
    print(f"JPG saved to '{jpg_path}'")


def plot_learning_curve(rewards, save_path, window=100, title='Learning Curve',
                        show=False):
    """
    Plot total reward per episode with a moving-average smoothing and save it.

    Args:
        rewards (list): total reward per episode.
        save_path (str): path to save the PNG figure.
        window (int): window size for the moving average.
        title (str): figure title.
        show (bool): if True, call plt.show() (blocks until closed).

    Returns:
        str: the path the figure was saved to.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    # Raw rewards
    ax.plot(rewards, alpha=0.4, color='blue', label='Raw reward')

    # Moving average
    if len(rewards) >= window:
        moving_avg = [
            sum(rewards[i - window:i]) / window
            for i in range(window, len(rewards))
        ]
        ax.plot(range(window, len(rewards)), moving_avg,
                color='red', linewidth=2, label=f'{window}-episode MA')

    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Reward')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_figure(fig, save_path)
    if show:
        plt.show()
    plt.close(fig)
    return save_path


def plot_success_rate(success_rates, save_path, title='Success Rate',
                      show=False):
    """
    Plot the success-rate trajectory evaluated periodically during training.

    Args:
        success_rates (list): list of (episode, success_rate) tuples.
        save_path (str): path to save the PNG figure.
        title (str): figure title.
        show (bool): if True, call plt.show() (blocks until closed).

    Returns:
        str: the path the figure was saved to.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    if success_rates:
        episodes, rates = zip(*success_rates)
        ax.plot(episodes, rates, 'o-', color='green', markersize=4)
        interval = success_rates[0][0]
        ax.set_title(f'{title} (evaluated every {interval} episodes)')
    else:
        ax.text(0.5, 0.5, 'No success-rate data', ha='center', va='center',
                transform=ax.transAxes)
        ax.set_title(title)

    ax.set_xlabel('Episode')
    ax.set_ylabel('Success Rate')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    save_figure(fig, save_path)
    if show:
        plt.show()
    plt.close(fig)
    return save_path


if __name__ == "__main__":
    import argparse

    from train import train
    from utils import make_env
    from config import (EPISODES, IS_SLIPPERY,
                        LEARNING_CURVE_SLIPPERY_PATH,
                        SUCCESS_RATE_SLIPPERY_PATH)

    parser = argparse.ArgumentParser(
        description="Train and plot learning curve + success rate")
    parser.add_argument('--slippery', type=lambda v: v.lower() in ('1', 'true', 'yes'),
                        default=IS_SLIPPERY, help="is_slippery (default: config)")
    args = parser.parse_args()

    print(f"Training ({'slippery' if args.slippery else 'non-slippery'})...")
    env = make_env(is_slippery=args.slippery)
    agent, rewards, success_rates = train(env=env, episodes=EPISODES,
                                          verbose=True)
    env.close()

    env_label = 'slippery' if args.slippery else 'non-slippery'
    plot_learning_curve(rewards, LEARNING_CURVE_SLIPPERY_PATH if args.slippery
                        else 'outputs/learning_curve_non_slippery.png',
                        title=f'Learning Curve ({env_label})')
    plot_success_rate(success_rates, SUCCESS_RATE_SLIPPERY_PATH if args.slippery
                      else 'outputs/success_rate_non_slippery.png',
                      title=f'Success Rate ({env_label})')