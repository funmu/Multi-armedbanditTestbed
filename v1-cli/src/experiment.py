"""
Experiment Runner for 10-Armed Bandit Testbed

This module runs experiments comparing different greedy action value methods.
"""

import numpy as np
from typing import List, Dict, Tuple
from bandit import BanditProblem
from agents import (
    ActionValueAgent, GreedyAgent, EpsilonGreedyAgent, 
    OptimisticGreedyAgent, UCBAgent, GradientAgent
)


class BanditExperiment:
    """
    Runs experiments with bandit agents.
    """
    
    def __init__(self, agent: ActionValueAgent, bandit_problem: BanditProblem):
        """
        Initialize experiment.
        
        Args:
            agent: The agent to test
            bandit_problem: The bandit problem instance
        """
        self.agent = agent
        self.bandits = bandit_problem
        
    def run(self, num_steps: int) -> Dict:
        """
        Run the experiment for a given number of steps.
        
        Args:
            num_steps: Number of time steps to run
            
        Returns:
            Dictionary containing experiment results
        """
        # Replicate agent for each bandit
        agents = [self.__class__._create_agent_copy(self.agent) 
                  for _ in range(self.bandits.num_bandits)]
        
        rewards = np.zeros((self.bandits.num_bandits, num_steps))
        optimal_actions = np.zeros((self.bandits.num_bandits, num_steps), dtype=bool)
        
        optimal_action_indices = self.bandits.get_optimal_actions()
        
        for step in range(num_steps):
            # Each agent selects an action
            actions = np.array([agent.select_action() for agent in agents])
            
            # Get rewards from bandits
            step_rewards = self.bandits.step(actions)
            
            # Update agents
            for i, agent in enumerate(agents):
                agent.update(actions[i], step_rewards[i])
            
            # Track results
            rewards[:, step] = step_rewards
            optimal_actions[:, step] = (actions == optimal_action_indices)
        
        return {
            'rewards': rewards,
            'optimal_actions': optimal_actions,
            'agents': agents
        }
    
    @staticmethod
    def _create_agent_copy(agent: ActionValueAgent) -> ActionValueAgent:
        """Create a independent copy of an agent."""
        agent_class = type(agent)
        
        if isinstance(agent, GreedyAgent):
            return GreedyAgent(agent.k)
        elif isinstance(agent, EpsilonGreedyAgent):
            return EpsilonGreedyAgent(agent.k, agent.epsilon)
        elif isinstance(agent, OptimisticGreedyAgent):
            return OptimisticGreedyAgent(agent.k, initial_value=agent.q_estimates[0])
        elif isinstance(agent, UCBAgent):
            return UCBAgent(agent.k, agent.c)
        elif isinstance(agent, GradientAgent):
            return GradientAgent(agent.k, agent.learning_rate)
        else:
            raise ValueError(f"Unknown agent type: {agent_class}")


class Testbed:
    """
    Main testbed for comparing multiple agents.
    """
    
    def __init__(self, num_bandits: int = 2000, k: int = 10, num_steps: int = 1000):
        """
        Initialize testbed.
        
        Args:
            num_bandits: Number of independent bandit problems
            k: Number of arms per bandit
            num_steps: Number of time steps per experiment
        """
        self.num_bandits = num_bandits
        self.k = k
        self.num_steps = num_steps
        self.bandit_problem = BanditProblem(num_bandits=num_bandits, k=k)
        self.results = {}
    
    def run_agent(self, agent: ActionValueAgent, agent_name: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run agent on the testbed.
        
        Args:
            agent: The agent to test
            agent_name: Name for the agent (for tracking results)
            
        Returns:
            Tuple of (average_rewards, optimal_action_percentage)
        """
        print(f"Running {agent_name}...")
        
        experiment = BanditExperiment(agent, self.bandit_problem)
        results = experiment.run(self.num_steps)
        
        rewards = results['rewards']
        optimal_actions = results['optimal_actions']
        
        # Compute statistics
        average_rewards = np.mean(rewards, axis=0)
        optimal_action_percentage = np.mean(optimal_actions, axis=0) * 100
        
        # Cumulative average reward
        cumulative_rewards = np.cumsum(rewards, axis=1) / np.arange(1, self.num_steps + 1)
        cumulative_average = np.mean(cumulative_rewards, axis=0)
        
        self.results[agent_name] = {
            'average_rewards': average_rewards,
            'optimal_action_percentage': optimal_action_percentage,
            'cumulative_average': cumulative_average,
            'all_rewards': rewards,
            'optimal_actions': optimal_actions
        }
        
        return average_rewards, optimal_action_percentage
    
    def get_summary(self) -> Dict:
        """Get summary statistics for all agents."""
        summary = {}
        for agent_name, data in self.results.items():
            summary[agent_name] = {
                'final_average_reward': data['average_rewards'][-1],
                'average_percent_optimal': np.mean(data['optimal_action_percentage']),
                'cumulative_average_reward': np.mean(data['cumulative_average'])
            }
        return summary
