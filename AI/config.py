"""Training configuration for BetaZero."""

from dataclasses import dataclass, field
from typing import Optional, List
from pathlib import Path
import torch


def resolve_device(requested: Optional[str] = None) -> str:
    """Resolve a user/config requested device to a usable torch device string.

    Rules:
    - requested is None or 'auto' -> prefer CUDA if available else CPU
    - requested starts with 'cuda' -> use it only if CUDA is available
      (otherwise fall back to CPU)
    - requested == 'cpu' -> always CPU
    """
    if requested is None:
        requested = "auto"

    requested = str(requested).strip().lower()
    if requested in {"", "auto"}:
        return "cuda" if torch.cuda.is_available() else "cpu"

    if requested == "cpu":
        return "cpu"

    if requested.startswith("cuda"):
        # Covers 'cuda' and 'cuda:0' style strings.
        return requested if torch.cuda.is_available() else "cpu"

    raise ValueError(f"Unsupported device '{requested}'. Use 'auto', 'cpu', or 'cuda' (optionally 'cuda:N').")


@dataclass
class TrainingConfig:
    """Configuration for BetaZero training."""
    
    # Board dimensions (from C++ engine)
    board_width: int = 5
    board_height: int = 6
    # Input planes:
    # - 10 piece planes (5 piece types × 2 colors; no knights in this variant)
    # - 1 side-to-move plane (all 1s if White to move else 0s)
    # - 1 repetition count plane (0, 0.5, or 1.0 for 0, 1, or 2+ repetitions)
    # - 1 halfmove clock plane (normalized 0-1, for 50-move rule awareness)
    num_planes: int = 13
    
    # Network architecture (smaller for limited GPU)
    num_channels: int = 64        # Reduced from 256 in original AlphaZero
    num_res_blocks: int = 6       # Reduced from 19-39 in original
    policy_size: int = 430        # Compact encoding: only valid (from,to) pairs
                                  # (horizontal + vertical + diagonal moves)
    
    # MCTS parameters
    num_simulations: int = 200
    cpuct: float = 1.5
    # Self-play exploration:
    dirichlet_alpha: float = 0.5
    dirichlet_eps: float = 0.35
    temperature: float = 1.0
    temp_drop_move: int = 30
    mcts_batch_size: int = 64
    
    # FPU (First Play Urgency) - use parent value for unvisited nodes
    fpu_reduction: float = 0.25   # Reduction from parent value for unvisited children
    use_fpu: bool = True          # Whether to use FPU (false = use Q=0)
    
    # Draw detection
    max_game_moves: int = 500     # Maximum moves before forced draw
    fifty_move_limit: int = 100   # Half-moves for 50-move rule (100 = 50 full moves)

    # Training shaping for drawn games
    # Apply a small negative value only for "uninteresting" draws (repetition / 50-move).
    draw_penalty_threefold: float = -0.05
    draw_penalty_fifty_move: float = -0.05
    
    # Self-play parameters
    num_parallel_games: int = 16
    games_per_iteration: int = 100
    max_moves_per_game: int = 500
    
    # Training parameters
    batch_size: int = 256
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    lr_schedule_steps: List[int] = field(default_factory=lambda: [100, 200, 300])
    lr_schedule_gamma: float = 0.1
    epochs_per_iteration: int = 3  # Train multiple epochs per iteration for better sample efficiency
    
    # Mixed precision training (AMP)
    use_amp: bool = True          # Enable automatic mixed precision for faster training
    
    # Data augmentation
    # Uses C++ MoveEncoder flip table for correct policy transformation
    use_augmentation: bool = True  # Enable board symmetry augmentation
    
    # Entropy regularization
    entropy_weight: float = 0.01  # Weight for entropy bonus in policy loss
    
    # Performance optimizations  
    use_jit: bool = True          # Use TorchScript JIT compilation
    cudnn_benchmark: bool = True  # Enable cuDNN benchmark mode
    
    # Replay buffer
    buffer_size: int = 100_000
    min_buffer_size: int = 10_000   # Minimum examples before training starts
    
    # Checkpointing
    checkpoint_interval: int = 10  # Save every N iterations
    eval_interval: int = 5         # Evaluate every N iterations
    
    # Device
    device: str = field(default_factory=lambda: resolve_device("auto"))
    
    # Paths
    checkpoint_dir: str = "AI/model_weights"
    log_dir: str = "AI/logs"

    def __post_init__(self) -> None:
        """Normalize filesystem paths.

        The UI can be launched with a working directory that isn't the repo root.
        Resolve relative paths against the project root (the folder containing 'AI/').
        """
        project_root = Path(__file__).resolve().parents[1]

        try:
            ckpt = Path(self.checkpoint_dir)
            if not ckpt.is_absolute():
                self.checkpoint_dir = str((project_root / ckpt).resolve())
        except Exception:
            pass

        try:
            logs = Path(self.log_dir)
            if not logs.is_absolute():
                self.log_dir = str((project_root / logs).resolve())
        except Exception:
            pass
    
    def get_mcts_config(self):
        """Convert to MCTS C++ config format."""
        import GameEnginePython as ge
        config = ge.MCTSConfig()
        config.num_simulations = self.num_simulations
        config.cpuct = self.cpuct
        config.dirichlet_alpha = self.dirichlet_alpha
        config.dirichlet_eps = self.dirichlet_eps
        config.temperature = self.temperature
        config.temp_drop_move = self.temp_drop_move
        config.batch_size = self.mcts_batch_size
        config.add_noise = True
        # FPU settings
        config.fpu_reduction = self.fpu_reduction
        config.use_fpu = self.use_fpu
        # Draw detection settings
        config.max_game_moves = self.max_game_moves
        config.fifty_move_limit = self.fifty_move_limit
        return config


# Preset configurations for different hardware
SMALL_CONFIG = TrainingConfig(
    num_channels=32,
    num_res_blocks=4,
    num_simulations=100,
    mcts_batch_size=32,
    batch_size=128,
    games_per_iteration=50,
    num_parallel_games=8,
    epochs_per_iteration=2,
)

MEDIUM_CONFIG = TrainingConfig(
    num_channels=64,
    num_res_blocks=8,
    num_simulations=100,
    mcts_batch_size=64,
    batch_size=128,
    games_per_iteration=80,
    num_parallel_games=16,
    epochs_per_iteration=3,
)

LARGE_CONFIG = TrainingConfig(
    num_channels=128,
    num_res_blocks=12,
    num_simulations=200,
    mcts_batch_size=128,
    batch_size=256,
    games_per_iteration=100,
    num_parallel_games=24,
    epochs_per_iteration=4,
)
