#AlphaZero-style neural network and training for chess variant.

from .network import BetaZeroNet, create_network, create_network_for_training
from .trainer import BetaZeroTrainer
from .self_play import SelfPlayManager, OptimizedNeuralNetworkEvaluator
from .config import TrainingConfig, SMALL_CONFIG, MEDIUM_CONFIG, LARGE_CONFIG
from .replay_buffer import ReplayBuffer

__all__ = [
    "BetaZeroNet",
    "create_network",
    "create_network_for_training",
    "BetaZeroTrainer",
    "SelfPlayManager",
    "OptimizedNeuralNetworkEvaluator",
    "TrainingConfig",
    "SMALL_CONFIG",
    "MEDIUM_CONFIG", 
    "LARGE_CONFIG",
    "ReplayBuffer",
]
