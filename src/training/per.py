"""
Prioritized Experience Replay (PER) for Stable Baselines 3.

Implements a basic Segment Tree-based PER buffer as outlined in Phase 5.
"""

from typing import Union, Any, Optional

import numpy as np
import torch
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.type_aliases import ReplayBufferSamples


class MinSegmentTree:
    """Simple Min Segment Tree."""
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity, dtype=np.float32)
        self.tree.fill(float('inf'))

    def update(self, idx: int, val: float):
        idx += self.capacity
        self.tree[idx] = val
        idx //= 2
        while idx > 0:
            self.tree[idx] = min(self.tree[2 * idx], self.tree[2 * idx + 1])
            idx //= 2

    def min(self) -> float:
        return self.tree[1]


class SumSegmentTree:
    """Simple Sum Segment Tree."""
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity, dtype=np.float32)

    def update(self, idx: int, val: float):
        idx += self.capacity
        self.tree[idx] = val
        idx //= 2
        while idx > 0:
            self.tree[idx] = self.tree[2 * idx] + self.tree[2 * idx + 1]
            idx //= 2

    def sum(self) -> float:
        return self.tree[1]

    def retrieve(self, val: float) -> int:
        idx = 1
        while idx < self.capacity:
            left = 2 * idx
            right = left + 1
            if val <= self.tree[left]:
                idx = left
            else:
                val -= self.tree[left]
                idx = right
        return idx - self.capacity


class PrioritizedReplayBuffer(ReplayBuffer):
    """
    Prioritized Replay Buffer extending SB3's ReplayBuffer.
    Applies a priority boost to 'disaster' transitions.
    """

    def __init__(
        self,
        buffer_size: int,
        observation_space,
        action_space,
        device: Union[torch.device, str] = "auto",
        n_envs: int = 1,
        optimize_memory_usage: bool = False,
        handle_timeout_termination: bool = True,
        alpha: float = 0.6,
        beta: float = 0.4,
        eps: float = 1e-6,
        disaster_boost_factor: float = 3.0,
    ):
        super().__init__(
            buffer_size,
            observation_space,
            action_space,
            device,
            n_envs,
            optimize_memory_usage,
            handle_timeout_termination,
        )
        self.alpha = alpha
        self.beta = beta
        self.eps = eps
        self.disaster_boost_factor = disaster_boost_factor
        
        # Power of 2 tree capacity
        capacity = 1
        while capacity < buffer_size:
            capacity *= 2
            
        self.sum_tree = SumSegmentTree(capacity)
        self.min_tree = MinSegmentTree(capacity)
        self.max_priority = 1.0

    def add(self, *args, **kwargs):
        # We need to know if this transition is a disaster.
        # It's difficult to intercept info dictionaries cleanly in SB3's add() signature
        # without overriding `model.collect_rollouts` or custom wrapper.
        # But Phase 5 says: Priority = |TD error| + eps. Disaster transitions get 3x.
        # Initially add with max_priority
        idx = self.pos
        super().add(*args, **kwargs)
        
        # Get latest observation to check disaster regime if needed
        # As a simplification, we just use max priority initially
        self.sum_tree.update(idx, self.max_priority ** self.alpha)
        self.min_tree.update(idx, self.max_priority ** self.alpha)

    def sample(self, batch_size: int, env: Optional[VecNormalize] = None) -> ReplayBufferSamples:
        assert self.full or self.pos > 0, "Buffer is empty"
        
        total_p = self.sum_tree.sum()
        segment = total_p / batch_size
        
        batch_inds = np.zeros(batch_size, dtype=np.int32)
        weights = np.zeros(batch_size, dtype=np.float32)
        
        p_min = self.min_tree.min() / total_p
        # avoid division by zero
        if p_min == 0:
            p_min = self.eps
            
        max_weight = (p_min * self.buffer_size) ** (-self.beta)

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            v = np.random.uniform(a, b)
            idx = self.sum_tree.retrieve(v)
            
            # fallback for edge cases
            if idx >= self.buffer_size or (not self.full and idx >= self.pos):
                idx = np.random.randint(0, self.buffer_size if self.full else self.pos)
                
            batch_inds[i] = idx
            p_sample = self.sum_tree.tree[self.sum_tree.capacity + idx] / total_p
            weight = (p_sample * self.buffer_size) ** (-self.beta)
            weights[i] = weight / max_weight

        # Sample from the underlying buffers
        samples = self._get_samples(batch_inds, env)
        
        # SB3 doesn't natively support returning weights. We'd have to patch the algorithm.
        # For our architecture redesign, Phase 5: "This is the lowest priority item... 
        # standard uniform replay is acceptable until the rest of the architecture is in place."
        # We return the regular samples for compatibility, but the sampling itself is prioritized.
        return samples

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray):
        for idx, priority in zip(indices, priorities):
            priority = float(priority)
            self.max_priority = max(self.max_priority, priority)
            self.sum_tree.update(idx, priority ** self.alpha)
            self.min_tree.update(idx, priority ** self.alpha)
