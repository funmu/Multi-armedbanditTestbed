# 10-Armed Bandit Testbed: Greedy Action Value Methods

A comprehensive implementation of the k-armed bandit problem to analyze and compare different greedy exploration strategies in reinforcement learning.

## Project Overview

This project implements a classical **10-armed bandit testbed** used extensively in reinforcement learning research to evaluate the performance of different action value estimation methods. Each "arm" represents a different slot machine, and pulling an arm returns a stochastic reward.

### Key Problems Addressed

1. **Exploration-Exploitation Tradeoff**: How to balance trying new actions vs. exploiting known good actions
2. **Action Value Estimation**: How to accurately estimate the expected reward of each action
3. **Convergence Speed**: How quickly different methods learn the optimal policy

## Mathematical Background

### The k-Armed Bandit Problem

At each time step $t$:
- The agent selects an action $A_t \in \{1, 2, ..., k\}$
- The environment returns a reward $R_t \sim \mathcal{N}(q_*(A_t), 1)$
- $q_*(a)$ is the true expected value of action $a$ (initially unknown)
- Goal: Maximize cumulative reward $\sum_{t=1}^T R_t$

### Action Value Estimation

The estimated action value at time $t$:
$$Q_t(a) = \frac{\sum_{i=1}^{t-1} R_i \cdot \mathbb{1}_{A_i = a}}{N_t(a)}$$

Where $N_t(a)$ is the number of times action $a$ has been selected before time $t$.

**Incremental Implementation**:
$$Q_{n+1}(a) = Q_n(a) + \frac{1}{n+1}(R_n - Q_n(a))$$

### Methods Implemented

#### 1. **Greedy**
- Always selects: $A_t = \arg\max_a Q_t(a)$
- **Pros**: Converges quickly to a local optimum
- **Cons**: Gets stuck with suboptimal actions, never recovers

$$A_t = \arg\max_a Q_t(a)$$

#### 2. **ε-Greedy**
- With probability $\epsilon$: explore (random action)
- With probability $1-\epsilon$: exploit (greedy action)
- **Pros**: Simple, guaranteed to find optimum (asymptotically)
- **Cons**: Continues suboptimal exploration after convergence

$$A_t = \begin{cases}
\text{random action} & \text{with probability } \epsilon \\
\arg\max_a Q_t(a) & \text{with probability } 1-\epsilon
\end{cases}$$

#### 3. **Optimistic Initial Values**
- Initialize action values optimistically: $Q_1(a) = q_0 > q_*(a)$
- Use greedy action selection
- **Pros**: Natural exploration mechanism, no wasted exploration after convergence
- **Cons**: Requires prior knowledge of reward scale

#### 4. **Upper Confidence Bound (UCB)**
- Select action based on upper confidence bound:
- **Pros**: Theoretically optimal rate of convergence
- **Cons**: More complex, requires tuning of confidence parameter $c$

$$A_t = \arg\max_a \left[ Q_t(a) + c\sqrt{\frac{\ln t}{N_t(a)}} \right]$$

where $c$ controls exploration intensity.

## Project Structure

```
greedymethods/
├── main.py              # Entry point - runs complete testbed
├── src/
│   ├── bandit.py        # 10-armed bandit environment
│   ├── agents.py        # Agent implementations (greedy, ε-greedy, UCB, etc.)
│   └── experiment.py    # Experiment runner and testbed
├── data/
│   ├── bandit_comparison.png  # Main results visualization
│   ├── summary_stats.png      # Summary statistics
│   └── results.csv            # Numerical results
└── README.md            # This file
```

## File Descriptions

### `src/bandit.py`
Implements the k-armed bandit environment:
- `KArmedBandit`: Single bandit with k arms
- `BanditProblem`: Multiple independent bandit instances for statistical analysis

**Key Methods**:
- `step(action)`: Returns reward for given action
- `get_optimal_action()`: Returns index of best arm
- `get_optimal_reward()`: Returns maximum possible reward

### `src/agents.py`
Implements various action value agents:
- `ActionValueAgent`: Base class with incremental value updates
- `GreedyAgent`: Pure greedy selection
- `EpsilonGreedyAgent`: ε-greedy exploration
- `OptimisticGreedyAgent`: Optimistic initialization
- `UCBAgent`: Upper confidence bound
- `GradientAgent`: Gradient bandit method (bonus)

### `src/experiment.py`
Runs experiments and collects statistics:
- `BanditExperiment`: Single experiment runner
- `Testbed`: Coordinates multiple agents across bandit problems

**Key Methods**:
- `run_agent(agent, name)`: Run agent and collect metrics
- `get_summary()`: Get summary statistics

### `main.py`
Main entry point that:
1. Configures the testbed parameters
2. Creates and runs all agents
3. Generates performance visualizations
4. Saves results to CSV

## Usage

### Installation

```bash
# Navigate to project directory
cd greedymethods

# No external dependencies beyond standard scientific Python
# Required: numpy, matplotlib
pip install numpy matplotlib
```

### Running the Testbed

```bash
python main.py
```

This will:
1. Run 5 different methods (Pure Greedy, ε-Greedy variants, Optimistic, UCB)
2. Test each on 2000 independent 10-armed bandits
3. Run for 1000 time steps each
4. Generate visualization plots and CSV results

### Expected Output

Console output shows:
- Configuration parameters
- Progress updates for each agent
- Summary statistics for each method
- File paths for saved results

Results are saved in the `data/` folder:
- `bandit_comparison.png`: 4-panel comparison plot
- `summary_stats.png`: Summary statistics
- `results.csv`: Numerical results table

## Understanding the Results

### Key Metrics

1. **Average Reward**: Mean reward per timestep
   - Higher is better
   - Shows exploitation effectiveness

2. **Percent Optimal Actions**: % of timesteps where optimal action was selected
   - Higher is better
   - Shows whether agent found the best arm

3. **Cumulative Average Reward**: Average of all cumulative rewards up to each timestep
   - Reflects early learning efficiency
   - Important for sample efficiency

### Typical Behavior

- **Greedy**: Fast initial learning but gets stuck (low optimal %)
- **ε-Greedy (ε=0.01)**: Slower initial learning but finds optimum (high final reward)
- **ε-Greedy (ε=0.1)**: Faster than ε=0.01 but explores longer
- **Optimistic**: Balanced exploration and exploitation
- **UCB**: Often performs best with good exploration-exploitation balance

## Customization

### Changing Testbed Parameters

Edit `main.py`:

```python
NUM_BANDITS = 2000      # Number of independent bandit instances
K_ARMS = 10             # Number of arms per bandit
NUM_STEPS = 1000        # Time steps per experiment
```

### Adjusting Agent Parameters

In `main.py` `agents` dictionary:

```python
agents = {
    'ε-Greedy (ε=0.01)': EpsilonGreedyAgent(k=K_ARMS, epsilon=0.01),
    'ε-Greedy (ε=0.1)': EpsilonGreedyAgent(k=K_ARMS, epsilon=0.1),
    'Optimistic (Q=5)': OptimisticGreedyAgent(k=K_ARMS, initial_value=5.0),
    'UCB (c=2)': UCBAgent(k=K_ARMS, c=2.0),
}
```

### Adding New Agents

1. Implement a new class in `src/agents.py` inheriting from `ActionValueAgent`
2. Implement `select_action()` and optionally `update()` methods
3. Add to agents dictionary in `main.py`
4. Update `_create_agent_copy()` in `experiment.py` if needed

## Theoretical Insights

### Regret Analysis

The **regret** at time $T$ is:
$$\text{Regret}(T) = T \cdot q_*(a^*) - \sum_{t=1}^T R_t$$

This represents the cumulative opportunity cost of not always playing the optimal action.

**Theoretical Regret Bounds**:
- Greedy: $O(T)$ (unbounded - catastrophic)
- ε-Greedy: $O(\ln T)$ (logarithmic - good)
- UCB: $O(\ln T)$ (optimal rate)
- Optimistic: $O(\ln T)$ (often performs well in practice)

### Why Methods Differ

1. **Exploration Strategy**: How to allocate samples to uncertain actions
2. **Exploitation**: How quickly to converge to optimal action
3. **Sample Efficiency**: Using limited samples effectively
4. **Stability**: Consistency across different bandit distributions

## References

This implementation is based on concepts from:
- Sutton & Barto: "Reinforcement Learning: An Introduction" (2nd Edition)
- Lattimore & Szepesvári: "Bandit Algorithms"

Key papers:
- Auer et al. (2002): "Finite-time Analysis of the Multiarmed Bandit Problem"
- Thompson (1933): "On the Likelihood that One Unknown Probability Exceeds Another..."

## Notes

- All bandits are initialized independently with different true values
- Rewards are Gaussian-distributed around the true action values
- Results averaged across 2000 independent runs for statistical significance
- Random seed can be set for reproducibility
- Incremental mean computations maintain numerical stability

## Extensions

Possible enhancements:
1. **Decaying ε**: Reduce exploration over time in ε-greedy
2. **Thompson Sampling**: Bayesian approach using posterior distributions
3. **Contextual Bandits**: Actions depend on context/state
4. **Non-stationary Rewards**: True values change over time
5. **Parallel Comparisons**: Visualize all agents on same plot types
6. **Parameter Sweeps**: Systematically vary parameters

Enjoy exploring the world of bandit algorithms!
