# Environment settings
ENV_NAME = 'FrozenLake-v1'
IS_SLIPPERY = True

# State/action space (4x4 grid = 16 states, 4 actions)
N_STATES = 16
N_ACTIONS = 4

# Hyperparameters
ALPHA = 0.1        # Learning rate
GAMMA = 0.99       # Discount factor
EPSILON = 0.1      # Exploration rate
EPISODES = 10000
TEST_EPISODES = 100

# Persistence
Q_TABLE_PATH = 'q_table.pkl'  # pickle file for the trained Q-table

# Animation
ANIMATION_FPS = 2.5  # playback speed (frames per second) in animate.py
