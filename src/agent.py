import numpy as np
from config import (N_STATES, N_ACTIONS, ALPHA, GAMMA, EPSILON,
                    EPSILON_MIN, EPSILON_DECAY)

class QLearningAgent:
    """
    Tabular Q-learning agent for discrete state and action spaces.
    """
    def __init__(self, n_states=None, n_actions=None, alpha=None, gamma=None, epsilon=None):
        """
        Initialise the Q-table and hyperparameters.

        Args:
            n_states (int): number of states (default: from config)
            n_actions (int): number of actions (default: from config)
            alpha (float): learning rate (default: from config)
            gamma (float): discount factor (default: from config)
            epsilon (float): exploration rate (default: from config)
        """
        self.n_states = n_states if n_states is not None else N_STATES
        self.n_actions = n_actions if n_actions is not None else N_ACTIONS
        self.alpha = alpha if alpha is not None else ALPHA
        self.gamma = gamma if gamma is not None else GAMMA
        self.epsilon = epsilon if epsilon is not None else EPSILON
        self.epsilon_min = EPSILON_MIN
        self.epsilon_decay = EPSILON_DECAY

        # Initialise Q-table with zeros
        self.q_table = np.zeros((self.n_states, self.n_actions))

    def act(self, state, explore=True):
        """
        Select an action using an epsilon-greedy policy.

        Args:
            state (int): current state index.
            explore (bool): if True, may choose a random action.

        Returns:
            int: action index (0..n_actions-1).
        """
        if explore and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        # Random tie-breaking among equal-valued actions prevents the agent
        # from getting stuck on action 0 when the Q-table is all zeros.
        row = self.q_table[state]
        max_val = row.max()
        candidates = np.flatnonzero(row == max_val)
        return int(np.random.choice(candidates))

    def update(self, state, action, reward, next_state, done):
        """
        Perform a single Q-learning update step.

        Args:
            state (int): current state.
            action (int): action taken.
            reward (float): immediate reward.
            next_state (int): next state.
            done (bool): whether the episode ended.
        """
        # Best Q-value in the next state (0 if terminal)
        best_next = 0 if done else np.max(self.q_table[next_state])

        # Temporal Difference target and error
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.q_table[state, action]

        # Update Q-value
        self.q_table[state, action] += self.alpha * td_error

    def decay_epsilon(self):
        """
        Decay the exploration rate multiplicatively, flooring at epsilon_min.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def get_policy(self):
        """
        Return the greedy policy (deterministic) derived from the Q-table.

        Returns:
            np.ndarray: array of shape (n_states,) with the best action per state.
        """
        # Random tie-breaking among equal-valued actions (see `act`).
        q = self.q_table
        max_vals = q.max(axis=1, keepdims=True)
        # Mask of all actions that achieve the row maximum.
        mask = q == max_vals
        # Pick one of the ties uniformly at random per state.
        policy = np.empty(self.n_states, dtype=int)
        for s in range(self.n_states):
            policy[s] = np.random.choice(np.flatnonzero(mask[s]))
        return policy
