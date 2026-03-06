"""
Greedy Action Value Methods

This module implements various greedy algorithms for the multi-armed bandit problem:
- Greedy
- Epsilon-Greedy
- Optimistic Initial Values
- UCB (Upper Confidence Bound)
"""

import numpy as np
from typing import Optional, Tuple


class ActionValueAgent:
    """
    Base class for action value estimation methods.
    """
    
    def __init__(self, k: int, initial_value: float = 0.0):
        """
        Initialize the agent.
        
        Args:
            k: Number of actions (arms)
            initial_value: Initial estimate for action values
        """
        self.k = k
        self.q_estimates = np.full(k, initial_value, dtype=float)
        self.action_counts = np.zeros(k, dtype=int)
        self.t = 0  # Total steps
        
    def select_action(self) -> int:
        """Select an action. Must be implemented by subclasses."""
        raise NotImplementedError
    
    def update(self, action: int, reward: float):
        """
        Update action value estimate using incremental mean.
        
        Args:
            action: The action that was taken
            reward: The reward received
        """
        self.action_counts[action] += 1
        self.t += 1
        
        # Incremental mean update
        self.q_estimates[action] += (reward - self.q_estimates[action]) / self.action_counts[action]
    
    def get_estimates(self) -> np.ndarray:
        """Get current action value estimates."""
        return self.q_estimates.copy()


class GreedyAgent(ActionValueAgent):
    """
    Pure Greedy Agent: Always selects the action with the highest estimated value.
    """
    
    def select_action(self) -> int:
        """Select the action with highest estimated value."""
        # Break ties randomly
        max_value = np.max(self.q_estimates)
        best_actions = np.where(self.q_estimates == max_value)[0]
        return np.random.choice(best_actions)


class EpsilonGreedyAgent(ActionValueAgent):
    """
    Epsilon-Greedy Agent: Exploits with probability (1-epsilon), explores with probability epsilon.
    """
    
    def __init__(self, k: int, epsilon: float, initial_value: float = 0.0):
        """
        Initialize epsilon-greedy agent.
        
        Args:
            k: Number of actions
            epsilon: Exploration probability
            initial_value: Initial estimate for action values
        """
        super().__init__(k, initial_value)
        self.epsilon = epsilon
    
    def select_action(self) -> int:
        """
        Select action: epsilon probability to explore (random), 
        (1-epsilon) probability to exploit (greedy).
        """
        if np.random.random() < self.epsilon:
            # Explore: select random action
            return np.random.randint(self.k)
        else:
            # Exploit: select greedy action
            max_value = np.max(self.q_estimates)
            best_actions = np.where(self.q_estimates == max_value)[0]
            return np.random.choice(best_actions)


class OptimisticGreedyAgent(ActionValueAgent):
    """
    Optimistic Initial Values Agent: Uses optimistic initial values to encourage exploration.
    """
    
    def __init__(self, k: int, initial_value: float = 5.0):
        """
        Initialize optimistic greedy agent.
        
        Args:
            k: Number of actions
            initial_value: Optimistic initial estimate (default: 5.0)
        """
        super().__init__(k, initial_value)
    
    def select_action(self) -> int:
        """Select the action with highest estimated value."""
        max_value = np.max(self.q_estimates)
        best_actions = np.where(self.q_estimates == max_value)[0]
        return np.random.choice(best_actions)


class UCBAgent(ActionValueAgent):
    """
    Upper Confidence Bound Agent: Balances exploration and exploitation using confidence bounds.
    """
    
    def __init__(self, k: int, c: float = 2.0):
        """
        Initialize UCB agent.
        
        Args:
            k: Number of actions
            c: Confidence parameter (controls exploration)
        """
        super().__init__(k, initial_value=0.0)
        self.c = c
    
    def select_action(self) -> int:
        """
        Select action based on UCB formula:
        A_t = argmax_a [Q_t(a) + c * sqrt(ln(t) / N_t(a))]
        """
        # Avoid division by zero for unvisited actions
        unvisited = self.action_counts == 0
        if np.any(unvisited):
            # Prioritize unvisited actions
            return np.random.choice(np.where(unvisited)[0])
        
        # Calculate UCB values
        ln_t = np.log(self.t)
        ucb_values = self.q_estimates + self.c * np.sqrt(ln_t / self.action_counts)
        
        # Select action with highest UCB value
        max_ucb = np.max(ucb_values)
        best_actions = np.where(ucb_values == max_ucb)[0]
        return np.random.choice(best_actions)


class GradientAgent(ActionValueAgent):
    """
    Gradient Bandit Agent: Uses gradient ascent with softmax policy.
    
    This doesn't directly estimate action values but uses a preference-based approach.
    """
    
    def __init__(self, k: int, learning_rate: float = 0.1):
        """
        Initialize gradient agent.
        
        Args:
            k: Number of actions
            learning_rate: Step size for preference updates
        """
        self.k = k
        self.learning_rate = learning_rate
        self.H = np.zeros(k)  # Action preferences
        self.t = 0
        self.average_reward = 0.0
    
    def select_action(self) -> int:
        """Select action according to softmax of preferences."""
        # Compute softmax probabilities
        exp_H = np.exp(self.H - np.max(self.H))  # Subtract max for numerical stability
        probabilities = exp_H / np.sum(exp_H)
        return np.random.choice(self.k, p=probabilities)
    
    def update(self, action: int, reward: float):
        """
        Update preferences using gradient ascent.
        
        Args:
            action: The action that was taken
            reward: The reward received
        """
        self.t += 1
        
        # Update average reward baseline
        self.average_reward += (reward - self.average_reward) / self.t
        
        # Compute softmax probabilities
        exp_H = np.exp(self.H - np.max(self.H))
        probabilities = exp_H / np.sum(exp_H)
        
        # Update preferences
        baseline = self.average_reward
        for a in range(self.k):
            if a == action:
                self.H[a] += self.learning_rate * (reward - baseline) * (1 - probabilities[a])
            else:
                self.H[a] -= self.learning_rate * (reward - baseline) * probabilities[a]
    
    def get_estimates(self) -> np.ndarray:
        """Return softmax probabilities as a proxy for action values."""
        exp_H = np.exp(self.H - np.max(self.H))
        return exp_H / np.sum(exp_H)
