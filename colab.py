import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from tqdm import trange
from abc import ABC, abstractmethod

matplotlib.use('Agg')

class Environment:
    def __init__(self, k_arm=10, base_reward=0., seed=None):
        self.k = k_arm
        self.base_reward = base_reward
        self.seed = seed
        self.reset()

    def reset(self):
        if self.seed is not None:
            np.random.seed(self.seed)
        # Real reward for each action
        self.q_true = np.random.randn(self.k) + self.base_reward
        self.best_action = np.argmax(self.q_true)

    def get_reward(self, action):
        # Generate the reward under N(real reward, 1)
        return np.random.randn() + self.q_true[action]
    
    class Agent(ABC):
    def __init__(self, k_arm=10, initial_estimate=0.):
        self.k = k_arm
        self.initial = initial_estimate
        self.reset()

    def reset(self):
        # Estimation for each action
        self.q_estimation = np.zeros(self.k) + self.initial

    @abstractmethod
    def act(self):
        pass

    @abstractmethod
    def update(self, action, reward):
        pass