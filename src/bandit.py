"""
10-Armed Bandit Environment

This module implements a k-armed bandit problem where each arm has a 
normally distributed reward with a fixed mean and variance.
"""

import numpy as np
from typing import Tuple


class KArmedBandit:
    """
    A k-armed bandit environment.
    
    Each arm has a true reward distribution N(q*(a), 1) where q*(a) is the
    true action value.
    """
    
    def __init__(self, k: int = 10, random_seed: int = None):
        """
        Initialize the bandit.
        
        Args:
            k: Number of arms (default: 10)
            random_seed: Random seed for reproducibility
        """
        self.k = k
        self.random_seed = random_seed
        
        if random_seed is not None:
            np.random.seed(random_seed)
        
        # Initialize true action values from N(0, 1)
        self.q_true = np.random.normal(0, 1, k)
        
    def step(self, action: int) -> float:
        """
        Execute an action and return the reward.
        
        Args:
            action: Index of the arm to pull (0 to k-1)
            
        Returns:
            Reward sampled from N(q*(action), 1)
        """
        if action < 0 or action >= self.k:
            raise ValueError(f"Invalid action {action}. Must be between 0 and {self.k-1}")
        
        # Return reward from normal distribution centered at true value
        reward = np.random.normal(self.q_true[action], 1)
        return reward
    
    def get_optimal_action(self) -> int:
        """
        Get the action with the highest true value.
        
        Returns:
            Index of the optimal action
        """
        return np.argmax(self.q_true)
    
    def get_optimal_reward(self) -> float:
        """
        Get the maximum possible true reward value.
        
        Returns:
            Maximum true action value
        """
        return np.max(self.q_true)
    
    def get_true_values(self) -> np.ndarray:
        """Get the true action values."""
        return self.q_true.copy()


class BanditProblem:
    """
    A collection of independent bandit environments for statistical analysis.
    """
    
    def __init__(self, num_bandits: int = 2000, k: int = 10):
        """
        Initialize multiple independent bandits.
        
        Args:
            num_bandits: Number of independent bandit instances
            k: Number of arms per bandit
        """
        self.num_bandits = num_bandits
        self.k = k
        self.bandits = [KArmedBandit(k=k) for _ in range(num_bandits)]
        
    def step(self, actions: np.ndarray) -> np.ndarray:
        """
        Execute actions across all bandits.
        
        Args:
            actions: Array of shape (num_bandits,) with actions for each bandit
            
        Returns:
            Array of rewards of shape (num_bandits,)
        """
        rewards = np.array([
            self.bandits[i].step(actions[i]) 
            for i in range(self.num_bandits)
        ])
        return rewards
    
    def get_optimal_actions(self) -> np.ndarray:
        """Get optimal action for each bandit."""
        return np.array([b.get_optimal_action() for b in self.bandits])
    
    def get_optimal_rewards(self) -> np.ndarray:
        """Get optimal reward for each bandit."""
        return np.array([b.get_optimal_reward() for b in self.bandits])
