# Quick Start Guide

Get up and running with the 10-Armed Bandit Testbed in minutes!

## 5-Minute Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

That's it! Only numpy and matplotlib are required.

### 2. Run the Testbed

```bash
python main.py
```

This will:
- Run experiments comparing 5 different methods
- Test on 2000 independent 10-armed bandits
- Run for 1000 time steps each
- Generate visualization plots automatically
- Display results in the console

### 3. View Results

Results are saved in the `data/` folder:
- `bandit_comparison.png` - Main comparison plot (4 panels)
- `summary_stats.png` - Summary statistics
- `results.csv` - Numerical results table

## Understanding the Main Plot

The `bandit_comparison.png` shows 4 panels:

### 1. Average Reward Over Time (top-left)
- **What it shows**: Average reward per timestep
- **What to look for**: Higher lines = better exploitation
- **Interpretation**: 
  - Greedy: Fast rise then plateaus low (gets stuck)
  - ε-Greedy: Slower rise but reaches higher asymptote
  - UCB: Balanced rise to optimal

### 2. Percentage Optimal Actions (top-right)
- **What it shows**: How often the best arm is chosen
- **What to look for**: Lines approaching 100%
- **Interpretation**:
  - Greedy: Quick rise but stops early
  - ε-Greedy: Steady rise toward 100%
  - UCB: Smooth rise to high percentage

### 3. Cumulative Average Reward (bottom-left)
- **What it shows**: Average of all cumulative rewards
- **What to look for**: Lines approaching final reward level
- **Interpretation**: Shows learning efficiency in early trials

### 4. Final Reward Comparison (bottom-right)
- **What it shows**: Bar chart of final performance
- **What to look for**: Tallest bars = best final performance
- **Interpretation**: Direct comparison at end of experiment

## Method Quick Reference

| Method | Exploration | Best For | Pros | Cons |
|--------|-------------|----------|------|------|
| **Greedy** | None | Exploitation | Fast initial learning | Gets stuck easily |
| **ε-Greedy** | Random (ε%) | General use | Simple, reliable | Continues exploring |
| **Optimistic** | Novelty-seeking | Small problems | Natural exploration | Needs tuning |
| **UCB** | Confidence-based | Theory | Optimal rate | More complex |

## Run Examples

Try built-in examples to understand the framework:

```bash
python examples.py
```

This demonstrates:
1. Single bandit interaction
2. Training a greedy agent
3. Comparing two agents
4. Parameter sweeps
5. Custom experiments
6. Action value visualization

## Run Advanced Analysis

For deeper statistical analysis:

```bash
python analysis.py
```

Generates:
- Convergence curves with confidence intervals
- Regret analysis
- Reward distributions
- Phase-wise performance comparisons
- Statistical significance tests

## Customization

### Change Experiment Size

Edit `main.py`:
```python
NUM_BANDITS = 2000      # More bandits = more statistical reliability
K_ARMS = 10             # More arms = harder problem
NUM_STEPS = 1000        # More steps = better convergence assessment
```

### Add New Agents

Example: Add Decaying ε-Greedy

In `src/agents.py`:
```python
class DecayingEpsilonGreedyAgent(ActionValueAgent):
    def __init__(self, k: int, epsilon_start: float = 0.1):
        super().__init__(k, 0.0)
        self.epsilon_start = epsilon_start
    
    def select_action(self) -> int:
        epsilon = self.epsilon_start / (1 + self.t / 1000)  # Decay over time
        if np.random.random() < epsilon:
            return np.random.randint(self.k)
        else:
            max_value = np.max(self.q_estimates)
            best_actions = np.where(self.q_estimates == max_value)[0]
            return np.random.choice(best_actions)
```

Then add to `main.py`:
```python
agents = {
    # ... existing agents ...
    'Decaying ε': DecayingEpsilonGreedyAgent(k=K_ARMS),
}
```

### Reproduce Results

Set a random seed in `src/bandit.py`:
```python
def __init__(self, k: int = 10, random_seed: int = 42):  # Add seed parameter
```

Then use in `main.py`:
```python
testbed.bandit_problem = BanditProblem(num_bandits=NUM_BANDITS, k=K_ARMS)
```

## Common Questions

**Q: Why does my plot look different?**
A: Results vary due to randomness. Run multiple times or increase NUM_BANDITS for consistency.

**Q: Can I compare different problem sizes?**
A: Yes! Modify K_ARMS to test 5-armed, 20-armed bandits, etc.

**Q: How long does it take?**
A: With default settings (~5 seconds per agent). Reduce NUM_BANDITS or NUM_STEPS for faster runs.

**Q: Can I add noise to the bandit?**
A: Yes! Modify KArmedBandit.step() to adjust reward variance.

## Next Steps

1. **Explore the Code**: Read through `src/agents.py` to understand implementations
2. **Try Examples**: Run specific examples to see different aspects
3. **Modify Parameters**: Experiment with different epsilon values, confidence bounds
4. **Implement New Methods**: Add Thompson Sampling, Contextual Bandits, etc.
5. **Statistical Analysis**: Use analysis.py for deeper insights

## Key Concepts

### Exploration-Exploitation Tradeoff
- **Explore**: Try new actions to learn their reward
- **Exploit**: Use knowledge of good actions
- **Optimal Balance**: Different methods balance this differently

### Regret
- Cumulative opportunity cost of not always choosing the best arm
- Lower regret = more efficient learning
- Goal: O(ln T) regret (impossible to do better)

### Convergence
- How quickly the agent learns the optimal action
- Measured by final average reward and % optimal selections
- Trade-off between convergence speed and exploration

## Troubleshooting

**Import errors**: Make sure you're in the correct directory and `src/` path is correct

**Memory issues**: Reduce NUM_BANDITS to 100-500 for testing

**Slow execution**: Reduce NUM_STEPS or NUM_BANDITS

## Resources

- [Sutton & Barto RL Book - Chapter 2](http://incompleteideas.net/)
- [Regret Bounds for the Bandit Problem](https://arxiv.org/abs/cs/0111165)
- [Exploration Exploitation Tradeoff](https://blogs.princeton.edu/none/2014/03/18/the-exploitation-exploration-trade-off/)

---

**Ready to start?** Run `python main.py` now!
