# Introduction to Reinforcement Learning

A hands-on introduction to reinforcement learning with **tabular Q-learning** on the classic
**Frozen Lake** environment. The project trains an epsilon-greedy Q-learning agent, measures its
success rate during training, plots a learning curve, visualises the learned greedy policy and
Q-table, and animates the trained agent navigating the frozen lake.

The environment is the 4×4 **Frozen Lake** from [Gymnasium](https://gymnasium.farama.org/) — a grid
of 16 states (Start, Frozen, Hole, Goal) where the agent must cross from the start tile to the goal
without falling into a hole. With the slippery surface enabled, chosen actions succeed only part of
the time, which makes the problem genuinely stochastic.

## Features

- **Tabular Q-learning agent** with an epsilon-greedy exploration policy.
- **Dual-environment training** — runs the full pipeline for *both* the slippery (stochastic) and the
  non-slippery (deterministic) Frozen Lake, saving a separate Q-table for each.
- **Training loop** that records per-episode rewards and evaluates the success rate every 500
  episodes.
- **Separate diagrams** — a learning curve and a success-rate figure are saved independently for
  each environment (4 diagrams in total).
- **Q-table depiction** — each learned Q-table is rendered as an annotated heatmap and saved as a
  PNG (2 depictions in total).
- **Policy and Q-table visualisation** rendered as an arrow grid plus a per-state Q-value listing.
- **Animation** that plays back one greedy episode in a live Gymnasium render window for each
  trained model.
- **Persisted Q-table** saved to and loaded from a pickle file, so an agent can be trained once and
  replayed many times.
- **Centralised configuration** — every tunable value lives in one settings module.

## Project Structure

```
introduction-to-reinforcement-learning/
├── requirements.txt       # Pinned Python dependencies
├── outputs/               # All generated artifacts (Q-tables, diagrams)
│   ├── q_table_slippery.pkl            # Trained Q-table (slippery env)
│   ├── q_table_non_slippery.pkl        # Trained Q-table (non-slippery env)
│   ├── learning_curve_slippery.png     # Learning curve (slippery env)
│   ├── learning_curve_non_slippery.png # Learning curve (non-slippery env)
│   ├── success_rate_slippery.png       # Success rate (slippery env)
│   ├── success_rate_non_slippery.png   # Success rate (non-slippery env)
│   ├── q_table_slippery.png            # Q-table heatmap (slippery env)
│   └── q_table_non_slippery.png        # Q-table heatmap (non-slippery env)
└── src/
    ├── __init__.py        # Package marker
    ├── config.py          # Central settings module (all tunables)
    ├── agent.py           # QLearningAgent class
    ├── train.py           # Training loop + Q-table save/load
    ├── utils.py           # Environment factory and evaluation helpers
    ├── animate.py         # Live playback of a trained agent
    ├── plot_results.py    # Learning-curve and success-rate plotters
    ├── visulize_policy.py # Policy + Q-table text/heatmap visualisation
    └── main.py            # Dual-environment pipeline entry point
```

## Requirements

- Python 3.9+
- The dependencies listed in `requirements.txt` (NumPy, Gymnasium, Matplotlib, pygame-ce and their
  transitive dependencies).

## Installation

Clone the repository and install the dependencies into a virtual environment:

```bash
git clone https://github.com/babak-abad/introduction-to-reinforcement-learning.git
cd introduction-to-reinforcement-learning
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

## Usage

The simplest way to run everything end to end is the dual-environment pipeline entry point. For
**each** of the slippery and non-slippery Frozen Lake environments it trains the agent (20,000
episodes by default), saves the Q-table, saves a learning-curve figure, saves a success-rate
figure, saves a Q-table heatmap depiction, and finally animates the trained agent in a live
Gymnasium window:

```bash
python src/main.py
```

All artifacts are written to the `outputs/` directory. The individual scripts can also be run on
their own.

### Train the agent

Run the training loop for the configured number of episodes. Use `--slippery` to toggle the
environment type (it defaults to the value in `config.py`):

```bash
python src/train.py --slippery True
python src/train.py --slippery False
```

Optional flags let you override the number of episodes and the output path:

```bash
python src/train.py --episodes 20000 --out outputs/q_table_non_slippery.pkl
```

### Plot the learning curve and success rate

Train (if needed) and save a learning-curve figure and a success-rate figure. Two independent
diagrams are produced per environment:

```bash
python src/plot_results.py --slippery True
python src/plot_results.py --slippery False
```

### Visualise the policy and Q-table

Print the greedy policy as an arrow grid and the learned Q-values per state:

```bash
python src/visulize_policy.py
```

### Animate the trained agent

Play back one greedy episode in a live Gymnasium window, loading a saved Q-table (train first if
no table exists yet). Run once per model:

```bash
python src/animate.py --load outputs/q_table_slippery.pkl --slippery True
python src/animate.py --load outputs/q_table_non_slippery.pkl --slippery False
```

Adjust the playback speed with `--fps`:

```bash
python src/animate.py --load outputs/q_table_non_slippery.pkl --fps 5 --slippery False
```

## Configuration

All tunable values are defined in `src/config.py` so that behaviour can be changed in a single
place. No values are hard-coded in the source modules.

| Setting            | Default         | Description                                                   |
| ------------------ | --------------- | ------------------------------------------------------------- |
| `ENV_NAME`         | `FrozenLake-v1` | Gymnasium environment identifier.                             |
| `IS_SLIPPERY`      | `True`          | Whether the ice is slippery (stochastic transitions).         |
| `N_STATES`         | `16`            | Number of discrete states (4×4 grid).                         |
| `N_ACTIONS`        | `4`             | Number of discrete actions (left, down, right, up).           |
| `ALPHA`            | `0.1`           | Q-learning learning rate.                                     |
| `GAMMA`            | `0.99`          | Discount factor for future rewards.                           |
| `EPSILON`          | `0.1`           | Exploration rate for the epsilon-greedy policy.               |
| `EPISODES`         | `20000`         | Number of training episodes per environment.                  |
| `TEST_EPISODES`    | `100`           | Number of greedy episodes used to evaluate the success rate.  |
| `OUTPUT_DIR`       | `outputs`       | Directory where all generated artifacts are written.          |
| `Q_TABLE_SLIPPERY_PATH` | `outputs/q_table_slippery.pkl` | Q-table for the slippery env. |
| `Q_TABLE_NON_SLIPPERY_PATH` | `outputs/q_table_non_slippery.pkl` | Q-table for the non-slippery env. |
| `ANIMATION_FPS`    | `2.5`           | Playback speed (frames per second) used by `animate.py`.      |

## How It Works

The agent maintains a table of Q-values — one row per state, one column per action — that estimates
the expected long-term reward of taking each action in each state. During training it follows an
**epsilon-greedy policy**: with probability `EPSILON` it picks a random action to explore, otherwise
it picks the action with the highest Q-value for the current state.

After each step it applies the temporal-difference Q-learning update:

```
Q(s, a) <- Q(s, a) + alpha * (reward + gamma * max_a' Q(s', a') - Q(s, a))
```

where `s` is the current state, `a` the action taken, `s'` the resulting next state, and the
`max_a' Q(s', a')` term is the best estimated value of the next state (zero for terminal states).
Over many episodes the Q-values converge toward the optimal action-value function, and the greedy
policy derived from them becomes the optimal crossing strategy.

## License

See the repository's license file for terms. Third-party library attributions are listed in
[`RESOURCES.md`](RESOURCES.md).