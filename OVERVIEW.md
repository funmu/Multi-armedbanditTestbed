# 10-Armed Bandit Testbed - Complete Overview

## What is This Project?

This is a **complete, research-grade implementation** of the classic 10-armed bandit problem used in reinforcement learning education and research. It provides a framework to design, run, and analyze experiments comparing different **greedy exploration strategies**.

## The Problem

Imagine you walk into a casino with 10 slot machines (arms). Each machine:
- Returns a random reward from a fixed distribution
- Has an unknown expected reward
- You must decide which to play (explore) or which to exploit

**Your Goal**: Maximize total reward while learning which machines are best

This is the **multi-armed bandit problem** - a fundamental problem in decision-making under uncertainty.

## What's Included

### Complete Implementation ✓

```
Core Framework:
├── Bandit Environment (K-armed bandits with Gaussian rewards)
├── 5+ Agent Implementations (Greedy, ε-Greedy, Optimistic, UCB, Gradient)
├── Experiment Runner (Single and batch experiments)
├── Statistical Analysis (Regret, convergence, significance tests)
└── Visualization System (Publication-quality plots)

Documentation:
├── README.md - Full technical documentation
├── QUICKSTART.md - Fast setup guide
├── IMPLEMENTATION_GUIDE.md - Complete overview
├── Inline code comments - Detailed explanations
└── 6 runnable examples - Learn by doing

Scripts:
├── main.py - Run complete testbed (5 methods, 2000 bandits, 1000 steps)
├── analysis.py - Advanced statistical analysis
├── examples.py - Tutorial with 6 examples
└── config.py - Configuration management
```

## How It Works

### Flow Diagram

```
1. Initialize Bandit Problem
   └─ Create 2000 independent 10-armed bandits
   └─ Each arm has random true reward N(μ, 1)

2. For Each Agent to Test (Greedy, ε-Greedy, UCB, etc.):
   └─ For Each Bandit:
      └─ For 1000 timesteps:
         ├─ Agent selects action based on learned values
         ├─ Get reward from bandit
         ├─ Update Q-estimates
         └─ Record statistics

3. Analyze Results
   ├─ Average reward per timestep
   ├─ Optimal action percentage
   ├─ Regret analysis
   └─ Statistical comparisons

4. Visualize
   ├─ Performance curves
   ├─ Regret plots
   ├─ Distribution analyses
   └─ Comparative bar charts
```

## Quick Example

```python
from src.agents import EpsilonGreedyAgent
from src.bandit import KArmedBandit

# Create a 10-armed bandit
bandit = KArmedBandit(k=10)

# Create an agent that explores 10% of the time
agent = EpsilonGreedyAgent(k=10, epsilon=0.1)

# Run for 1000 timesteps
for step in range(1000):
    # Agent selects action
    action = agent.select_action()
    
    # Get reward
    reward = bandit.step(action)
    
    # Agent learns
    agent.update(action, reward)

# Check performance
print(f"Learned values: {agent.q_estimates}")
print(f"Best arm: {bandit.get_optimal_action()}")
```

## Methods Implemented

### 1. **Pure Greedy**
Always plays the arm with highest estimated value
- **Formula**: $A_t = \arg\max_a Q_t(a)$
- **Behavior**: Gets stuck quickly
- **Optimality**: No (fails to explore)

### 2. **ε-Greedy**
Explores with probability ε, exploits with probability 1-ε
- **Formula**: Random action w.p. ε, else greedy
- **Behavior**: Continuous exploration, good convergence
- **Optimality**: Yes (asymptotically)

### 3. **Optimistic Initial Values**
Initialize all values high, use greedy selection
- **Formula**: $Q_1(a) = 5.0$ (optimistic), then greedy
- **Behavior**: Natural exploration through optimism
- **Optimality**: Yes (with right initial value)

### 4. **Upper Confidence Bound (UCB)**
Select based on confidence intervals
- **Formula**: $A_t = \arg\max_a [Q_t(a) + c\sqrt{\frac{\ln t}{N_t(a)}}]$
- **Behavior**: Theoretically optimal
- **Optimality**: Yes (optimal regret bound)

### 5. **Gradient Bandit** (Bonus)
Update action preferences with gradient ascent
- **Formula**: Softmax policy with bandit gradient
- **Behavior**: Smooth preference evolution
- **Optimality**: Yes (asymptotically)

## Understanding the Results

When you run the testbed, you get performance metrics on 2000 independent problems:

### Key Metrics

| Metric | What It Means | Good Value |
|--------|---------------|-----------|
| **Final Reward** | Average reward at end | Higher |
| **% Optimal** | How % of actions are optimal | Higher (100% ideal) |
| **Cum Avg Reward** | Running average efficiency | Higher |
| **Regret** | Total opportunity cost | Lower |

### Typical Findings

- **Greedy**: Fast start, low final (gets stuck)
- **ε-Greedy(0.01)**: Slow start, high final (good balance)
- **ε-Greedy(0.1)**: Medium start, medium final (over-explores)
- **Optimistic**: Fast convergence, high final (elegant)
- **UCB**: Smooth, high final (best theoretical)

## Files and Their Purpose

```
greedymethods/
│
├── 📄 README.md
│   └─ Full technical documentation with math
│
├── 📄 QUICKSTART.md
│   └─ Fast setup and usage guide (5 minutes)
│
├── 📄 IMPLEMENTATION_GUIDE.md
│   └─ Detailed overview of what was built
│
├── 📄 OVERVIEW.md (this file)
│   └─ High-level project explanation
│
├── 🎯 main.py
│   └─ Run: python main.py
│   └─ Runs 5 methods on 2000 bandits, generates plots
│
├── 📊 analysis.py
│   └─ Run: python analysis.py
│   └─ Statistical analysis with regret curves
│
├── 🎓 examples.py
│   └─ Run: python examples.py
│   └─ 6 examples: single bandit, agent, comparisons, etc.
│
├── ⚙️ config.py
│   └─ Configuration for experiments
│
├── 📋 requirements.txt
│   └─ Dependencies (numpy, matplotlib)
│
├── 📁 src/
│   ├── bandit.py - Bandit environment
│   ├── agents.py - Agent implementations (5+ algorithms)
│   └── experiment.py - Experiment framework
│
└── 📁 data/
    ├── bandit_comparison.png - Main results plot
    ├── summary_stats.png - Statistical summary
    ├── results.csv - Numerical results
    └── advanced_analysis/ - Detailed analysis plots
```

## Getting Started (3 Ways)

### Way 1: Fast Start (5 minutes)
```bash
pip install -r requirements.txt
python main.py
# View results in data/bandit_comparison.png
```

### Way 2: Learn by Example (15 minutes)
```bash
python examples.py
# Read through examples 1-6
# Understand the API and classes
```

### Way 3: Deep Dive (1 hour)
```bash
# 1. Read README.md for theory
# 2. Read src/agents.py to see implementations
# 3. Read src/experiment.py to understand experiment flow
# 4. Modify config.py to run custom experiments
# 5. Run analysis.py for detailed insights
```

## Real-World Applications

The bandit framework applies to:

1. **Clinical Trials**: Which treatment to give patients?
2. **A/B Testing**: Which website version should users see?
3. **Recommendation Systems**: Which items to recommend?
4. **Resource Allocation**: Where to allocate limited resources?
5. **Portfolio Optimization**: Which investments to make?
6. **Feature Selection**: Which features to explore?

## Advanced Features

Available for exploration:

- **Parameter Sweeps**: Test different epsilon values systematically
- **Statistical Tests**: T-tests, confidence intervals
- **Regret Analysis**: Theoretical and empirical regret bounds
- **Custom Agents**: Implement your own algorithms
- **Problem Variants**: Non-stationary rewards, contextual bandits
- **Reproducibility**: Set random seeds for exact replication

## Mathematical Foundation

### Action-Value Estimation
$$Q_t(a) = \frac{1}{N_t(a)} \sum_{i=1}^{t} R_i \cdot \mathbb{1}_{A_i = a}$$

**Incremental Update**:
$$Q_{n+1}(a) = Q_n(a) + \frac{1}{n+1}(R_n - Q_n(a))$$

### Regret Definition
$$\text{Regret}(T) = T \cdot q^* - \sum_{t=1}^T R_t$$

Where $q^* = \max_a q(a)$ is the optimal arm.

### Theoretical Bounds
- Greedy: $O(T)$ - unbounded, catastrophic
- ε-Greedy: $O(\ln T)$ - logarithmic, tight
- UCB: $O(\ln T)$ - optimal rate achievable

## Typical Workflow

1. **Understand the Problem**
   - Read README.md (theory and formulas)
   - Look at QUICKSTART.md (visual guide)

2. **Run Default Experiment**
   - `python main.py`
   - View plots in data/ folder
   - See how methods compare

3. **Run Examples**
   - `python examples.py`
   - Learn how to use the API
   - Understand each component

4. **Customize**
   - Edit main.py to test different methods
   - Edit config.py for different parameters
   - Add new agents in src/agents.py

5. **Analyze**
   - `python analysis.py` for detailed stats
   - Interpret regret curves
   - Compare methods statistically

6. **Extend**
   - Implement new algorithms
   - Test on different problem sizes
   - Explore theoretical predictions

## Key Insights from the Testbed

Running this testbed will teach you:

✓ **Exploration-Exploitation Tradeoff**: Why you can't always exploit  
✓ **Value Estimation**: How to learn about unknown rewards  
✓ **Convergence Rates**: Speed vs reliability trade-offs  
✓ **Regret Bounds**: Theoretical limits on performance  
✓ **Algorithm Design**: How to create effective learning algorithms  
✓ **Empirical Analysis**: How to measure algorithm performance  

## What You'll Learn

By working with this project, you'll understand:

- The fundamental structure of multi-armed bandit problems
- How different exploration strategies work
- The mathematics behind action-value methods
- How to design and run controlled experiments
- How to analyze algorithm performance
- How to implement reinforcement learning algorithms
- The exploration-exploitation tradeoff in depth

## Troubleshooting

**"Python not found"**
- Install Python from python.org
- Or use Anaconda

**"Module not found"**
- Run from project root directory
- Ensure src/ path is correct

**"Slow execution"**
- Reduce NUM_BANDITS (try 500)
- Reduce NUM_STEPS (try 500)

**"Results vary"**
- Normal due to randomness
- Use larger NUM_BANDITS for stability
- Set random seed for reproducibility

## Resources for Learning

**Recommended Reading**:
- Sutton & Barto, "Reinforcement Learning: An Introduction" (Chapter 2)
- Lattimore & Szepesvári, "Bandit Algorithms"

**Key Papers**:
- Auer et al. (2002): "Finite-time Analysis of the Multiarmed Bandit Problem"
- Thompson (1933): "On the Likelihood that One Unknown Probability Exceeds Another"

**Online Resources**:
- https://en.wikipedia.org/wiki/Multi-armed_bandit
- https://blog.openai.com/better-exploration-with-better-online-algorithms/

## Next Steps

1. **Run main.py** - See default results
2. **Read README.md** - Understand the theory
3. **Try examples.py** - Learn the API
4. **Modify parameters** - Experiment yourself
5. **Implement new method** - Test your own algorithm
6. **Run analysis.py** - Deep statistical dive

---

## Summary

You have a complete, production-ready system for:
- Learning about multi-armed bandits
- Comparing exploration strategies  
- Analyzing algorithm performance
- Conducting RL experiments
- Teaching reinforcement learning concepts

**The testbed is ready to use. Start with `python main.py`!**

Questions? Check README.md for technical details or examples.py for usage patterns.

Happy experimenting! 🎰📊📈
