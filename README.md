# Introduction to Reinforcement Learning

A hands-on introduction to **reinforcement learning** built around a tabular **Q-learning** agent that learns to solve OpenAI/Gymnasium's [Frozen Lake](https://gymnasium.farama.org/environments/toy_text/frozen_lake/) environment. The agent starts knowing nothing, explores a frozen 4×4 pond by trial and error, and gradually learns a policy that reliably guides it from the start tile to the goal without falling into a hole.

The repository contains the full learning pipeline: training, evaluation, plotting, policy/Q-table visualisation, and a live animation of the trained agent.

---

## Table of Contents

- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Results](#results)
- [Resources & license](#resources--license)

---

## How it works

### Q-learning in one paragraph

Q-learning is a **model-free, value-based** reinforcement-learning algorithm. For every possible (state, action) pair it maintains an estimate `Q(s, a)` of the *expected long-term reward* of taking action `a` in state `s`, and then acting optimally thereafter. After each step the agent updates one entry using the **temporal-difference (TD) update rule**:

```
Q(s, a)  ←  Q(s, a) + α · [ r + γ · max_a' Q(s', a') − Q(s, a) ]
```

where `α` is the learning rate, `γ` the discount factor, `r` the immediate reward, and `s'` the next state. Over thousands of episodes this recursion drives the Q-values toward the optimal action-value function `Q*`, and the agent simply picks, in each state, the action with the largest `Q`.

### Exploration

Action selection follows an **epsilon-greedy (ε-greedy)** policy: with probability `ε` the agent explores by taking a random action, otherwise it exploits its current knowledge (`argmax` of the Q-row). This balances discovering new routes with reinforcing the best one found so far.

### The environment — Frozen Lake

A 4×4 grid (`SFFF`/`FHFH`/`FFFH`/`HFFG`) with 16 discrete states and 4 discrete actions (left, down, right, up). `is_slippery=True` makes each action stochastic — the agent may slip perpendicular to its intended direction — so even the optimal policy is not guaranteed to succeed on every run.

| Symbol | Meaning |
|:---:|---|
| `S` | Start tile |
| `F` | Frozen surface (safe) |
| `H` | Hole (terminal — episode fails) |
| `G` | Goal (terminal — episode succeeds, reward +1) |

Reward is **sparse**: `+1` for reaching the goal, `0` everywhere else (including falling into a hole).

---

## Project structure

All runnable source lives under `src/`. Settings are centralised in one module — no hyper-parameters are hard-coded elsewhere (see [Configuration](#configuration)).

| File | Description |
|---|---|
| `src/main.py` | Full pipeline entry point: trains, evaluates, plots the learning curve, prints the policy and Q-table, then animates the agent. |
| `src/agent.py` | The `QLearningAgent` class — Q-table storage, ε-greedy action selection, the TD update step, and greedy-policy extraction. |
| `src/train.py` | The training loop (`train()`), periodic success-rate evaluation, and pickle-based save/load of the Q-table. Runnable as a script. |
| `src/utils.py` | Environment factory (`make_env`), single-episode roll-out (`test_episode`), and success-rate estimation (`compute_success_rate`). |
| `src/animate.py` | Loads a pickled Q-table and plays one greedy episode in a live window. Runnable as a script. |
| `src/config.py` | Central settings module: environment name, state/action sizes, hyper-parameters, persistence paths, animation FPS. |
| `src/plot_results.py` | Stand-alone script that trains and produces the `learning_curve.png` figure. |
| `src/visulize_policy.py` | Stand-alone script that prints the greedy policy (arrow grid) and the learned Q-table. |
| `requirements.txt` | Pinned Python dependencies. |

---

## Installation

**Requirements:** Python 3.10+ (the project uses modern Gymnasium 1.x APIs).

```bash
# 1. Clone the repository
git clone https://github.com/babak-abad/introduction-to-reinforcement-learning.git
cd introduction-to-reinforcement-learning

# 2. (Recommended) create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Run the complete pipeline (train → evaluate → plot → visualise → animate)

```bash
python src/main.py
```

This will:
1. train the agent for 10 000 episodes,
2. print the final success rate,
3. save `learning_curve.png`,
4. print the greedy policy and the learned Q-table to the console,
5. open a window and animate the trained agent.

### Train only (and save the Q-table)

```bash
python src/train.py --episodes 10000 --out q_table.pkl
```

### Animate an already-trained agent

```bash
python src/animate.py --load q_table.pkl --fps 2.5
```

### Generate just the learning-curve figure

```bash
python src/plot_results.py
```

### Print the learned policy and Q-table

```bash
python src/visulize_policy.py
```

---

## Configuration

All tunable values live in `src/config.py` — change them in one place to alter behaviour project-wide.

| Setting | Default | Description |
|---|:---:|---|
| `ENV_NAME` | `FrozenLake-v1` | Gymnasium environment identifier. |
| `IS_SLIPPERY` | `True` | Whether actions are stochastic (ice is slippery). |
| `N_STATES` | `16` | Number of discrete states (4×4 grid). |
| `N_ACTIONS` | `4` | Number of discrete actions (left/down/right/up). |
| `ALPHA` | `0.1` | Learning rate `α`. |
| `GAMMA` | `0.99` | Discount factor `γ`. |
| `EPSILON` | `0.1` | Exploration probability `ε`. |
| `EPISODES` | `10000` | Number of training episodes. |
| `TEST_EPISODES` | `100` | Episodes used for each success-rate evaluation. |
| `Q_TABLE_PATH` | `q_table.pkl` | Pickle file for the trained Q-table. |
| `ANIMATION_FPS` | `2.5` | Playback speed (frames per second) for the animation. |

---

## Results

After a full training run the repository contains:

- **`learning_curve.png`** — two-panel figure: total reward per episode (with a 100-episode moving average) on top, and the success rate evaluated every 500 episodes on the bottom.
- **`q_table.pkl`** — the trained 16×4 Q-table, pickled so it can be re-loaded for animation or further analysis without retraining.

With the default settings (`is_slippery=True`, 10 000 episodes) the agent typically reaches a success rate in the 0.70–0.85 range — high, but not perfect, reflecting the irreducible stochasticity of the slippery ice.

---

## Resources & license

- **Companion repository:** [github.com/babak-abad/introduction-to-reinforcement-learning](https://github.com/babak-abad/introduction-to-reinforcement-learning)
- **Full attribution** for every third-party library used by this project — including authors and explicit licences — is maintained in [`RESOURCES.md`](RESOURCES.md).