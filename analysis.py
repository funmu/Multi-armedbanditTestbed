"""
Advanced Analysis and Visualization

This script provides deeper analysis of the testbed results,
including statistical significance tests and detailed comparisons.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from experiment import Testbed
from agents import (
    GreedyAgent, EpsilonGreedyAgent, OptimisticGreedyAgent, UCBAgent
)


def run_detailed_analysis():
    """Run detailed analysis with statistical tests."""
    
    print("=" * 80)
    print("Advanced Testbed Analysis: Detailed Comparisons")
    print("=" * 80)
    print()
    
    # Configure smaller testbed for analysis (adjust as needed)
    NUM_BANDITS = 1000
    K_ARMS = 10
    NUM_STEPS = 500
    
    print(f"Running analysis with {NUM_BANDITS} bandits, {NUM_STEPS} steps...")
    print()
    
    testbed = Testbed(num_bandits=NUM_BANDITS, k=K_ARMS, num_steps=NUM_STEPS)
    
    agents = {
        'Greedy': GreedyAgent(k=K_ARMS),
        'ε=0.01': EpsilonGreedyAgent(k=K_ARMS, epsilon=0.01),
        'ε=0.1': EpsilonGreedyAgent(k=K_ARMS, epsilon=0.1),
        'Optimistic': OptimisticGreedyAgent(k=K_ARMS, initial_value=5.0),
        'UCB': UCBAgent(k=K_ARMS, c=2.0),
    }
    
    for agent_name, agent in agents.items():
        testbed.run_agent(agent, agent_name)
    
    # Statistical Analysis
    print("=" * 80)
    print("Statistical Analysis")
    print("=" * 80)
    print()
    
    # Extract rewards for all agents
    rewards_dict = {
        name: testbed.results[name]['all_rewards'] 
        for name in agents.keys()
    }
    
    # Pairwise comparisons
    agent_names = list(agents.keys())
    print("Pairwise T-Tests (Final Average Rewards):")
    print("-" * 80)
    
    for i, name1 in enumerate(agent_names):
        for name2 in agent_names[i+1:]:
            rewards1 = testbed.results[name1]['average_rewards']
            rewards2 = testbed.results[name2]['average_rewards']
            
            t_stat, p_value = stats.ttest_ind(rewards1, rewards2)
            
            mean_diff = np.mean(rewards1) - np.mean(rewards2)
            print(f"{name1:15} vs {name2:15}: diff={mean_diff:8.4f}, p-value={p_value:.4e}")
    
    print()
    print("=" * 80)
    print("Convergence Analysis (% Optimal Action by Phase)")
    print("=" * 80)
    print()
    
    # Divide experiment into phases
    phase_size = NUM_STEPS // 4
    phases = ['Early', 'Early-Mid', 'Late-Mid', 'Final']
    
    for agent_name in agent_names:
        optimal_actions = testbed.results[agent_name]['optimal_action_percentage']
        print(f"\n{agent_name}:")
        
        for phase_idx, phase_name in enumerate(phases):
            start = phase_idx * phase_size
            end = (phase_idx + 1) * phase_size if phase_idx < 3 else NUM_STEPS
            
            phase_optimal = np.mean(optimal_actions[start:end])
            print(f"  {phase_name:10} ({start:3d}-{end:3d}): {phase_optimal:6.2f}%")
    
    print()
    
    # Create detailed comparison plots
    create_advanced_plots(testbed, agent_names)
    
    print()
    print("=" * 80)
    print("Analysis complete! Check data/advanced_analysis/ for detailed plots.")
    print("=" * 80)


def create_advanced_plots(testbed: Testbed, agent_names: list):
    """Create advanced analysis plots."""
    
    output_dir = Path(__file__).parent / 'data' / 'advanced_analysis'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(agent_names)))
    
    # Plot 1: Convergence Curves with Confidence Intervals
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for agent_name, color in zip(agent_names, colors):
        all_rewards = testbed.results[agent_name]['all_rewards']
        
        # Calculate mean and std
        mean_rewards = np.mean(all_rewards, axis=0)
        std_rewards = np.std(all_rewards, axis=0)
        ci = 1.96 * std_rewards / np.sqrt(all_rewards.shape[0])
        
        ax.plot(mean_rewards, label=agent_name, color=color, linewidth=2)
        ax.fill_between(range(len(mean_rewards)), 
                        mean_rewards - ci, 
                        mean_rewards + ci, 
                        alpha=0.2, color=color)
    
    ax.set_xlabel('Time Steps', fontsize=12)
    ax.set_ylabel('Average Reward', fontsize=12)
    ax.set_title('Convergence Curves with 95% Confidence Intervals', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / '01_convergence_with_ci.png', dpi=300)
    print(f"  - Saved: 01_convergence_with_ci.png")
    plt.close()
    
    # Plot 2: Learning Rate Comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for agent_name, color in zip(agent_names, colors):
        all_rewards = testbed.results[agent_name]['all_rewards']
        cumsum_rewards = np.cumsum(all_rewards, axis=1)
        cumulative_avg = cumsum_rewards / np.arange(1, cumsum_rewards.shape[1] + 1)
        
        mean_cumavg = np.mean(cumulative_avg, axis=0)
        ax.plot(mean_cumavg, label=agent_name, color=color, linewidth=2.5, marker='o', 
                markevery=max(1, len(mean_cumavg)//10))
    
    ax.set_xlabel('Time Steps', fontsize=12)
    ax.set_ylabel('Cumulative Average Reward', fontsize=12)
    ax.set_title('Learning Rate: Cumulative Average Reward Growth', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / '02_learning_rate.png', dpi=300)
    print(f"  - Saved: 02_learning_rate.png")
    plt.close()
    
    # Plot 3: Regret Analysis
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Get maximum reward across agents
    all_means = np.array([np.mean(testbed.results[name]['average_rewards']) 
                          for name in agent_names])
    optimal_reward = np.max(all_means) * 1.1  # Use upper bound
    
    for agent_name, color in zip(agent_names, colors):
        avg_rewards = testbed.results[agent_name]['average_rewards']
        
        # Regret = cumulative opportunity cost
        regret = np.cumsum(optimal_reward - avg_rewards)
        ax.semilogy(regret, label=agent_name, color=color, linewidth=2)
    
    ax.set_xlabel('Time Steps', fontsize=12)
    ax.set_ylabel('Cumulative Regret (log scale)', fontsize=12)
    ax.set_title('Regret Analysis: Opportunity Cost of Suboptimal Choices', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    plt.savefig(output_dir / '03_regret_analysis.png', dpi=300)
    print(f"  - Saved: 03_regret_analysis.png")
    plt.close()
    
    # Plot 4: Reward Distribution Box Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    final_rewards = []
    labels = []
    
    for agent_name in agent_names:
        all_rewards = testbed.results[agent_name]['all_rewards']
        final_rewards.append(all_rewards[:, -1])  # Last timestep
        labels.append(agent_name)
    
    bp = ax.boxplot(final_rewards, labels=labels, patch_artist=True)
    
    # Color the boxes
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_ylabel('Final Reward', fontsize=12)
    ax.set_title('Distribution of Final Rewards Across Bandits', fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_dir / '04_reward_distribution.png', dpi=300)
    print(f"  - Saved: 04_reward_distribution.png")
    plt.close()
    
    # Plot 5: Step-wise Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Early phase (first 100 steps)
    for agent_name, color in zip(agent_names, colors):
        optimal_pct = testbed.results[agent_name]['optimal_action_percentage'][:100]
        ax1.plot(optimal_pct, label=agent_name, color=color, linewidth=2)
    
    ax1.set_xlabel('Time Steps', fontsize=11)
    ax1.set_ylabel('% Optimal Action', fontsize=11)
    ax1.set_title('Early Learning Phase (Steps 1-100)', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # Late phase (last 100 steps)
    for agent_name, color in zip(agent_names, colors):
        optimal_pct = testbed.results[agent_name]['optimal_action_percentage'][-100:]
        ax2.plot(optimal_pct, label=agent_name, color=color, linewidth=2)
    
    ax2.set_xlabel('Time Steps (relative to end)', fontsize=11)
    ax2.set_ylabel('% Optimal Action', fontsize=11)
    ax2.set_title('Final Learning Phase (Last 100 Steps)', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / '05_phase_comparison.png', dpi=300)
    print(f"  - Saved: 05_phase_comparison.png")
    plt.close()


if __name__ == '__main__':
    run_detailed_analysis()
