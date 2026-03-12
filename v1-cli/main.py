"""
Main Testbed Runner and Analysis

This script runs the 10-armed bandit testbed comparing different greedy methods.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from bandit import BanditProblem
from agents import (
    GreedyAgent, EpsilonGreedyAgent, OptimisticGreedyAgent, UCBAgent
)
from experiment import Testbed


def main():
    """Run the complete testbed experiment."""
    
    print("=" * 70)
    print("10-Armed Bandit Testbed: Greedy Action Value Methods")
    print("=" * 70)
    print()
    
    # Configure experiment
    NUM_BANDITS = 2000
    K_ARMS = 10
    NUM_STEPS = 1000
    
    print(f"Configuration:")
    print(f"  - Number of bandits: {NUM_BANDITS}")
    print(f"  - Number of arms: {K_ARMS}")
    print(f"  - Number of steps: {NUM_STEPS}")
    print()
    
    # Create testbed
    testbed = Testbed(num_bandits=NUM_BANDITS, k=K_ARMS, num_steps=NUM_STEPS)
    
    # Define agents to compare
    agents = {
        'Greedy': GreedyAgent(k=K_ARMS),
        'ε-Greedy (ε=0.01)': EpsilonGreedyAgent(k=K_ARMS, epsilon=0.01),
        'ε-Greedy (ε=0.1)': EpsilonGreedyAgent(k=K_ARMS, epsilon=0.1),
        'Optimistic (Q=5)': OptimisticGreedyAgent(k=K_ARMS, initial_value=5.0),
        'UCB (c=2)': UCBAgent(k=K_ARMS, c=2.0),
    }
    
    # Run agents
    print("Running experiments...")
    for agent_name, agent in agents.items():
        testbed.run_agent(agent, agent_name)
    
    print()
    print("=" * 70)
    print("Results Summary")
    print("=" * 70)
    print()
    
    summary = testbed.get_summary()
    for agent_name in agents.keys():
        stats = summary[agent_name]
        print(f"{agent_name}:")
        print(f"  - Final average reward: {stats['final_average_reward']:.4f}")
        print(f"  - Percent optimal action: {stats['average_percent_optimal']:.2f}%")
        print(f"  - Cumulative average reward: {stats['cumulative_average_reward']:.4f}")
        print()
    
    # Create visualizations
    print("Creating visualizations...")
    create_plots(testbed, agents)
    
    print()
    print("=" * 70)
    print("Testbed complete! Check the results in data/ directory.")
    print("=" * 70)


def create_plots(testbed: Testbed, agents: dict):
    """Create comparison plots."""
    
    output_dir = Path(__file__).parent / 'data'
    output_dir.mkdir(exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('10-Armed Bandit Testbed: Greedy Methods Comparison', fontsize=16)
    
    agent_names = list(agents.keys())
    colors = plt.cm.tab10(np.linspace(0, 1, len(agent_names)))
    
    # Plot 1: Average Reward Over Time
    ax = axes[0, 0]
    for agent_name, color in zip(agent_names, colors):
        rewards = testbed.results[agent_name]['average_rewards']
        ax.plot(rewards, label=agent_name, color=color, linewidth=2)
    ax.set_xlabel('Time Steps')
    ax.set_ylabel('Average Reward')
    ax.set_title('Average Reward Over Time')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Optimal Action Percentage Over Time
    ax = axes[0, 1]
    for agent_name, color in zip(agent_names, colors):
        optimal_pct = testbed.results[agent_name]['optimal_action_percentage']
        ax.plot(optimal_pct, label=agent_name, color=color, linewidth=2)
    ax.set_xlabel('Time Steps')
    ax.set_ylabel('% Optimal Action')
    ax.set_title('Percentage of Optimal Actions Over Time')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Cumulative Average Reward
    ax = axes[1, 0]
    for agent_name, color in zip(agent_names, colors):
        cum_avg = testbed.results[agent_name]['cumulative_average']
        ax.plot(cum_avg, label=agent_name, color=color, linewidth=2)
    ax.set_xlabel('Time Steps')
    ax.set_ylabel('Cumulative Average Reward')
    ax.set_title('Cumulative Average Reward Over Time')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Bar chart of final performance
    ax = axes[1, 1]
    final_rewards = [testbed.results[name]['average_rewards'][-1] for name in agent_names]
    bars = ax.bar(range(len(agent_names)), final_rewards, color=colors)
    ax.set_xticks(range(len(agent_names)))
    ax.set_xticklabels(agent_names, rotation=45, ha='right')
    ax.set_ylabel('Average Reward')
    ax.set_title('Final Average Reward (at step 1000)')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'bandit_comparison.png', dpi=300, bbox_inches='tight')
    print(f"  - Saved comparison plot to data/bandit_comparison.png")
    
    # Create individual reward distributions
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('Final Action Value Estimates by Agent', fontsize=14)
    axes = axes.flatten()
    
    for idx, agent_name in enumerate(agent_names):
        if idx >= len(axes):
            break
        
        ax = axes[idx]
        avg_rewards = testbed.results[agent_name]['average_rewards']
        optimal_pct = testbed.results[agent_name]['optimal_action_percentage']
        
        ax.text(0.5, 0.6, f'{agent_name}', 
                ha='center', va='center', fontsize=12, fontweight='bold',
                transform=ax.transAxes)
        ax.text(0.5, 0.4, f'Avg Reward: {avg_rewards[-1]:.4f}', 
                ha='center', va='center', fontsize=11,
                transform=ax.transAxes)
        ax.text(0.5, 0.25, f'Optimal %: {np.mean(optimal_pct):.1f}%', 
                ha='center', va='center', fontsize=11,
                transform=ax.transAxes)
        ax.axis('off')
    
    # Hide extra subplots
    for idx in range(len(agent_names), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'summary_stats.png', dpi=300, bbox_inches='tight')
    print(f"  - Saved summary stats to data/summary_stats.png")
    
    # Save results to CSV
    results_file = output_dir / 'results.csv'
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write('Agent,Final_Reward,Percent_Optimal,Cumulative_Avg\n')
        for agent_name in agent_names:
            stats = testbed.get_summary()[agent_name]
            f.write(f'{agent_name},{stats["final_average_reward"]:.6f},')
            f.write(f'{stats["average_percent_optimal"]:.2f},')
            f.write(f'{stats["cumulative_average_reward"]:.6f}\n')
    print(f"  - Saved results to data/results.csv")
    
    plt.close('all')


if __name__ == '__main__':
    main()
