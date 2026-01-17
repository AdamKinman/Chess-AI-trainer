# Replay buffer for storing and sampling training examples.

import numpy as np
from typing import List, Tuple
import pickle
import os

from .self_play import TrainingExample


# Import flip table from C++ at module load (lazy initialization)
_FLIP_TABLE = None

def _get_flip_table() -> np.ndarray:
    # Get the move flip lookup table from C++ MoveEncoder (cached).
    global _FLIP_TABLE
    if _FLIP_TABLE is None:
        try:
            import GameEnginePython as gep
            _FLIP_TABLE = np.array(gep.MoveEncoder.get_flip_table(), dtype=np.int32)
        except ImportError:
            # Fallback: identity mapping (no flip) if C++ module unavailable
            _FLIP_TABLE = np.arange(430, dtype=np.int32)
    return _FLIP_TABLE


class ReplayBuffer:
    """
    Circular buffer for storing training examples from self-play.
    
    Uses pre-allocated numpy arrays for efficient sampling without
    repeated memory allocations.
    """
    
    def __init__(self, capacity: int, board_shape: Tuple[int, int, int] = (15, 6, 5), 
                 policy_size: int = 430):
        """
        Initialize replay buffer with pre-allocated storage.
        
        Args:
            capacity: Maximum number of examples to store
            board_shape: Shape of board planes (num_planes, height, width)
            policy_size: Size of policy vector
        """
        self.capacity = capacity
        self.board_shape = board_shape
        self.policy_size = policy_size
        
        # Pre-allocated storage arrays
        self._boards = np.zeros((capacity, *board_shape), dtype=np.float32)
        self._policies = np.zeros((capacity, policy_size), dtype=np.float32)
        self._outcomes = np.zeros(capacity, dtype=np.float32)
        
        # Circular buffer state
        self._size = 0
        self._write_idx = 0
        
        # Index array for efficient sampling
        self._indices = np.arange(capacity)
    
    def add(self, example: TrainingExample):
        # Add a single example to the buffer.
        idx = self._write_idx
        
        # Store data in pre-allocated arrays
        self._boards[idx] = example.board_planes
        self._policies[idx] = example.policy
        self._outcomes[idx] = example.outcome
        
        # Update circular buffer state
        self._write_idx = (self._write_idx + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)
    
    def add_batch(self, examples: List[TrainingExample]):
        # Add multiple examples to the buffer.
        for ex in examples:
            self.add(ex)
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Sample a random batch of examples efficiently.
        
        Uses index-based sampling from pre-allocated arrays to avoid
        memory allocations and list conversions.
        
        Args:
            batch_size: Number of examples to sample
        
        Returns:
            Tuple of (boards, policies, outcomes) as numpy arrays
        """
        if self._size < batch_size:
            batch_size = self._size
        
        if self._size == 0:
            return (
                np.zeros((0, *self.board_shape), dtype=np.float32),
                np.zeros((0, self.policy_size), dtype=np.float32),
                np.zeros(0, dtype=np.float32)
            )
        
        # Efficient index-based sampling
        indices = np.random.choice(self._size, size=batch_size, replace=False)
        
        # Direct array indexing (no list conversion needed)
        boards = self._boards[indices].copy()  # Copy to avoid issues with async training
        policies = self._policies[indices].copy()
        outcomes = self._outcomes[indices].copy()
        
        return boards, policies, outcomes
    
    def sample_with_augmentation(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Sample with random data augmentation (vertical flip).
        
        For chess variants, vertical mirroring doubles effective data.
        Uses C++ MoveEncoder flip table for correct policy transformation.
        
        Args:
            batch_size: Number of examples to sample
        
        Returns:
            Tuple of (boards, policies, outcomes) as numpy arrays
        """
        boards, policies, outcomes = self.sample(batch_size)
        
        # Random vertical flip augmentation (50% chance per sample)
        flip_mask = np.random.rand(batch_size) > 0.5
        num_flipped = flip_mask.sum()
        
        if num_flipped > 0:
            # Flip board planes vertically (flip along height axis, which is axis 2)
            # Board shape is (batch, planes, height, width)
            boards[flip_mask] = np.flip(boards[flip_mask], axis=2)
            
            # Flip policy using C++ lookup table - this is the correct transformation
            flip_table = _get_flip_table()
            policies[flip_mask] = policies[flip_mask][:, flip_table]
        
        return boards, policies, outcomes
    
    def __len__(self) -> int:
        return self._size
    
    def is_ready(self, min_size: int) -> bool:
        # Check if buffer has enough examples for training.
        return self._size >= min_size
    
    def save(self, path: str):
        # Save buffer to disk.
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'capacity': self.capacity,
                'board_shape': self.board_shape,
                'policy_size': self.policy_size,
                'size': self._size,
                'write_idx': self._write_idx,
                'boards': self._boards[:self._size],
                'policies': self._policies[:self._size],
                'outcomes': self._outcomes[:self._size],
            }, f)
    
    def load(self, path: str):
        # Load buffer from disk.
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        self.capacity = data['capacity']
        self.board_shape = data.get('board_shape', (15, 6, 5))
        self.policy_size = data.get('policy_size', 430)
        
        # Reallocate if needed
        if self._boards.shape[0] != self.capacity:
            self._boards = np.zeros((self.capacity, *self.board_shape), dtype=np.float32)
            self._policies = np.zeros((self.capacity, self.policy_size), dtype=np.float32)
            self._outcomes = np.zeros(self.capacity, dtype=np.float32)
        
        # Load data
        size = data['size']
        self._boards[:size] = data['boards']
        self._policies[:size] = data['policies']
        self._outcomes[:size] = data['outcomes']
        self._size = size
        self._write_idx = data.get('write_idx', size % self.capacity)
    
    def clear(self):
        # Clear all examples from buffer.
        self._size = 0
        self._write_idx = 0
        # Don't need to zero arrays - they'll be overwritten
    
    def get_stats(self) -> dict:
        # Get buffer statistics.
        if self._size == 0:
            return {
                'size': 0,
                'capacity': self.capacity,
                'fill_ratio': 0.0,
            }
        
        outcomes = self._outcomes[:self._size]
        return {
            'size': self._size,
            'capacity': self.capacity,
            'fill_ratio': self._size / self.capacity,
            'win_ratio': float(np.mean(outcomes > 0)),
            'loss_ratio': float(np.mean(outcomes < 0)),
            'draw_ratio': float(np.mean(outcomes == 0)),
        }
