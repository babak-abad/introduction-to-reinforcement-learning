# Environment settings
ENV_NAME = 'FrozenLake-v1'
IS_SLIPPERY = True

# State/action space (4x4 grid = 16 states, 4 actions)
N_STATES = 16
N_ACTIONS = 4

# Hyperparameters
ALPHA = 0.1          # Learning rate
GAMMA = 0.99         # Discount factor
EPSILON = 0.5        # Initial exploration rate (high to discover the goal)
EPSILON_MIN = 0.01   # Minimum exploration rate
EPSILON_DECAY = 0.9995  # Multiplicative decay per episode
EPISODES = 20000
TEST_EPISODES = 100

# Output directory for all generated artifacts
OUTPUT_DIR = 'outputs'

# Persistence – per-environment Q-table pickles
Q_TABLE_PATH = 'q_table.pkl'  # legacy/default path (kept for backward compatibility)
Q_TABLE_SLIPPERY_PATH = 'outputs/q_table_slippery.pkl'
Q_TABLE_NON_SLIPPERY_PATH = 'outputs/q_table_non_slippery.pkl'

# Figures – learning curves (one per environment)
LEARNING_CURVE_SLIPPERY_PATH = 'outputs/learning_curve_slippery.png'
LEARNING_CURVE_NON_SLIPPERY_PATH = 'outputs/learning_curve_non_slippery.png'

# Figures – success rates (one per environment)
SUCCESS_RATE_SLIPPERY_PATH = 'outputs/success_rate_slippery.png'
SUCCESS_RATE_NON_SLIPPERY_PATH = 'outputs/success_rate_non_slippery.png'

# Figures – Q-table depictions / heatmaps (one per environment)
Q_TABLE_FIG_SLIPPERY_PATH = 'outputs/q_table_slippery.png'
Q_TABLE_FIG_NON_SLIPPERY_PATH = 'outputs/q_table_non_slippery.png'

# Animation
ANIMATION_FPS = 2.5  # playback speed (frames per second) in animate.py