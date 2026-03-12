"""
Configuration file for 10-Armed Bandit Testbed

This module contains configuration parameters for the testbed experiments.
You can modify these to run different experiments without changing main.py
"""

# Experiment Parameters
NUM_BANDITS = 2000          # Number of independent 10-armed bandit problems
K_ARMS = 10                 # Number of arms per bandit
NUM_STEPS = 1000            # Time steps per experiment
RANDOM_SEED = None          # Set to integer for reproducibility, None for random

# Agent Configurations
AGENTS_CONFIG = {
    'Greedy': {
        'class': 'GreedyAgent',
        'params': {}
    },
    'ε-Greedy (ε=0.01)': {
        'class': 'EpsilonGreedyAgent',
        'params': {'epsilon': 0.01}
    },
    'ε-Greedy (ε=0.1)': {
        'class': 'EpsilonGreedyAgent',
        'params': {'epsilon': 0.1}
    },
    'ε-Greedy (ε=0.05)': {
        'class': 'EpsilonGreedyAgent',
        'params': {'epsilon': 0.05}
    },
    'Optimistic (Q=5)': {
        'class': 'OptimisticGreedyAgent',
        'params': {'initial_value': 5.0}
    },
    'Optimistic (Q=10)': {
        'class': 'OptimisticGreedyAgent',
        'params': {'initial_value': 10.0}
    },
    'UCB (c=2)': {
        'class': 'UCBAgent',
        'params': {'c': 2.0}
    },
    'UCB (c=1)': {
        'class': 'UCBAgent',
        'params': {'c': 1.0}
    },
}

# Output Configuration
OUTPUT_DIR = 'data'
SAVE_PLOTS = True
SAVE_CSV = True
DPI_PLOTS = 300

# Plot Configuration
PLOT_STYLE = 'seaborn-v0_8-darkgrid'  # Set matplotlib style
FIGURE_SIZE = (14, 10)
LINE_WIDTH = 2.0
ALPHA_VALUE = 0.8

# Quick Experiment (for testing)
# Set to True to run a smaller testbed for quick testing
QUICK_EXPERIMENT = False

if QUICK_EXPERIMENT:
    NUM_BANDITS = 100
    NUM_STEPS = 100
