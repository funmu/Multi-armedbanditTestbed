"""
Examples and Quick Start Guide

This module demonstrates how to use the bandit framework programmatically.
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from bandit import KArmedBandit, BanditProblem
from agents import GreedyAgent, EpsilonGreedyAgent, OptimisticGreedyAgent, UCBAgent
from experiment import BanditExperiment, Testbed


def example_1_simple_single_bandit():
    """Example 1: Interact with a single bandit."""
    print("=" * 70)
    print("Example 1: Single Bandit Interaction")
    print("=" * 70)
    print()
    
    # Create a single 10-armed bandit
    bandit = KArmedBandit(k=10)
    
    print("Bandit created with true action values:")
    print(f"  {bandit.q_true}")
    print()
    
    print(f"Optimal arm: {bandit.get_optimal_action()}")
    print(f"Max reward: {bandit.get_optimal_reward():.4f}")
    print()
    
    # Pull each arm once
    print("Pulling each arm once:")
    for arm in range(10):
        reward = bandit.step(arm)
        print(f"  Arm {arm}: reward = {reward:.4f}")
    
    print()


def example_2_greedy_agent():
    """Example 2: Run a single agent on a bandit."""
    print("=" * 70)
    print("Example 2: Greedy Agent on Single Bandit")
    print("=" * 70)
    print()
    
    # Create bandit and agent
    bandit = KArmedBandit(k=10)
    agent = GreedyAgent(k=10)
    
    print(f"Initial Q estimates: {agent.q_estimates}")
    print()
    
    # Run for 100 steps
    cumulative_reward = 0
    for step in range(100):
        action = agent.select_action()
        reward = bandit.step(action)
        agent.update(action, reward)
        cumulative_reward += reward
    
    print(f"After 100 steps:")
    print(f"  Cumulative reward: {cumulative_reward:.2f}")
    print(f"  Average reward: {cumulative_reward/100:.4f}")
    print(f"  Q estimates: {np.round(agent.q_estimates, 2)}")
    print(f"  Best action selected: {np.argmax(agent.q_estimates)}")
    print(f"  Optimal action: {bandit.get_optimal_action()}")
    print()


def example_3_compare_two_agents():
    """Example 3: Compare two agents."""
    print("=" * 70)
    print("Example 3: Comparing Greedy vs ε-Greedy")
    print("=" * 70)
    print()
    
    NUM_RUNS = 100
    NUM_STEPS = 1000
    
    greedy_rewards = []
    epsilon_rewards = []
    
    for run in range(NUM_RUNS):
        if (run + 1) % 20 == 0:
            print(f"  Run {run + 1}/{NUM_RUNS}")
        
        # Create a new bandit for each run
        bandit = KArmedBandit(k=10)
        bandit_problem = BanditProblem(num_bandits=1, k=10)
        bandit_problem.bandits[0] = bandit
        
        # Greedy agent
        greedy_agent = GreedyAgent(k=10)
        experiment = BanditExperiment(greedy_agent, bandit_problem)
        results = experiment.run(NUM_STEPS)
        greedy_rewards.append(np.mean(results['rewards']))
        
        # ε-Greedy agent
        epsilon_agent = EpsilonGreedyAgent(k=10, epsilon=0.1)
        experiment = BanditExperiment(epsilon_agent, bandit_problem)
        results = experiment.run(NUM_STEPS)
        epsilon_rewards.append(np.mean(results['rewards']))
    
    print()
    print(f"Results over {NUM_RUNS} runs of {NUM_STEPS} steps each:")
    print(f"  Greedy:      {np.mean(greedy_rewards):.4f} ± {np.std(greedy_rewards):.4f}")
    print(f"  ε-Greedy:    {np.mean(epsilon_rewards):.4f} ± {np.std(epsilon_rewards):.4f}")
    print(f"  Improvement: {np.mean(epsilon_rewards) - np.mean(greedy_rewards):.4f}")
    print()


def example_4_parameter_sweep():
    """Example 4: Sweep epsilon values."""
    print("=" * 70)
    print("Example 4: Epsilon Parameter Sweep")
    print("=" * 70)
    print()
    
    epsilon_values = [0.0, 0.01, 0.05, 0.1, 0.2]
    testbed = Testbed(num_bandits=500, k=10, num_steps=500)
    
    results = {}
    for epsilon in epsilon_values:
        agent_name = f'ε={epsilon}'
        agent = EpsilonGreedyAgent(k=10, epsilon=epsilon)
        testbed.run_agent(agent, agent_name)
        
        stats = testbed.get_summary()[agent_name]
        results[epsilon] = stats['final_average_reward']
        print(f"ε={epsilon:.2f}: Final reward = {stats['final_average_reward']:.4f}")
    
    print()
    best_epsilon = max(results, key=results.get)
    print(f"Best epsilon: {best_epsilon} (reward: {results[best_epsilon]:.4f})")
    print()


def example_5_custom_experiment():
    """Example 5: Design a custom experiment."""
    print("=" * 70)
    print("Example 5: Custom Experiment Design")
    print("=" * 70)
    print()
    
    print("Comparing different exploration strategies on 10-armed bandit:")
    print()
    
    # Create testbed
    testbed = Testbed(num_bandits=1000, k=10, num_steps=2000)
    
    # Define custom agents
    agents = {
        'Pure Greedy': GreedyAgent(k=10),
        'Soft ε=0.05': EpsilonGreedyAgent(k=10, epsilon=0.05),
        'Optimistic': OptimisticGreedyAgent(k=10, initial_value=5.0),
        'UCB (c=2)': UCBAgent(k=10, c=2.0),
    }
    
    # Run agents
    for name, agent in agents.items():
        print(f"Running {name}...")
        testbed.run_agent(agent, name)
    
    # Display results
    print()
    print("Summary Results:")
    print("-" * 70)
    summary = testbed.get_summary()
    
    for agent_name in agents.keys():
        stats = summary[agent_name]
        print(f"\n{agent_name}:")
        print(f"  Final Avg Reward: {stats['final_average_reward']:.4f}")
        print(f"  % Optimal: {stats['average_percent_optimal']:.1f}%")
        print(f"  Cum Avg Reward: {stats['cumulative_average_reward']:.4f}")
    
    print()


def example_6_action_value_comparison():
    """Example 6: Compare final action value estimates."""
    print("=" * 70)
    print("Example 6: Action Value Estimates Comparison")
    print("=" * 70)
    print()
    
    # Create a bandit
    bandit = KArmedBandit(k=10)
    print(f"True action values: {np.round(bandit.q_true, 2)}")
    print()
    
    # Train different agents
    agents_to_test = {
        'Greedy': GreedyAgent(k=10),
        'ε-Greedy (0.1)': EpsilonGreedyAgent(k=10, epsilon=0.1),
        'Optimistic': OptimisticGreedyAgent(k=10, initial_value=5.0),
    }
    
    for agent_name, agent in agents_to_test.items():
        for _ in range(1000):
            action = agent.select_action()
            reward = bandit.step(action)
            agent.update(action, reward)
        
        print(f"\n{agent_name}:")
        print(f"  Learned estimates: {np.round(agent.q_estimates, 2)}")
        print(f"  Best arm selected: {np.argmax(agent.q_estimates)} (true best: {bandit.get_optimal_action()})")
        
        # Calculate MSE
        mse = np.mean((agent.q_estimates - bandit.q_true) ** 2)
        print(f"  MSE from true values: {mse:.4f}")
    
    print()


def run_all_examples():
    """Run all examples."""
    examples = [
        (example_1_simple_single_bandit, "Simple Single Bandit"),
        (example_2_greedy_agent, "Greedy Agent"),
        (example_3_compare_two_agents, "Comparing Two Agents"),
        (example_4_parameter_sweep, "Parameter Sweep"),
        (example_5_custom_experiment, "Custom Experiment"),
        (example_6_action_value_comparison, "Action Value Comparison"),
    ]
    
    for i, (example_func, description) in enumerate(examples):
        try:
            example_func()
        except Exception as e:
            print(f"Error running example: {e}")
        
        if i < len(examples) - 1:
            print("\n" + "=" * 70 + "\n")
    
    print("=" * 70)
    print("All examples completed!")
    print("=" * 70)


if __name__ == '__main__':
    # Uncomment the example you want to run, or call run_all_examples()
    
    # run_all_examples()
    # example_1_simple_single_bandit()
    # example_2_greedy_agent()
    # example_3_compare_two_agents()
    example_4_parameter_sweep()
    # example_5_custom_experiment()
    # example_6_action_value_comparison()
