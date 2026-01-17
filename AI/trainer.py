# BetaZero training loop.

import os
import time
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR
from torch.amp import autocast, GradScaler
from typing import Optional, List, Dict
import json

from .config import TrainingConfig, resolve_device
from .network import BetaZeroNet, create_network_for_training, count_parameters
from .self_play import SelfPlayManager
from .replay_buffer import ReplayBuffer


class BetaZeroTrainer:
    """
    AlphaZero-style training loop with performance optimizations.
    
    Alternates between:
    1. Self-play: Generate games using current network + MCTS
    2. Training: Update network on replay buffer samples
    3. Evaluation: Optionally evaluate against previous versions
    """
    
    def __init__(
        self,
        config: Optional[TrainingConfig] = None,
        model: Optional[BetaZeroNet] = None,
    ):
        """
        Initialize trainer.
        
        Args:
            config: Training configuration
            model: Pre-existing model (creates new if None)
        """
        self.config = config or TrainingConfig()
        requested_device = self.config.device
        self.device = resolve_device(requested_device)
        if str(requested_device).strip().lower().startswith("cuda") and self.device == "cpu":
            # Common situation: CPU-only PyTorch build installed.
            cuda_build = getattr(torch.version, "cuda", None)
            print(
                "WARNING: CUDA device was requested but is not available in this PyTorch build. "
                f"torch.version.cuda={cuda_build!r}. Falling back to CPU."
            )
            self.config.device = "cpu"
        else:
            self.config.device = self.device
        
        # Enable cuDNN benchmark for faster convolutions
        if self.config.cudnn_benchmark and torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = True
            print("cuDNN benchmark mode enabled")
        
        # Create or use provided model (use training variant without JIT)
        if model is not None:
            self.model = model.to(self.device)
        else:
            self.model = create_network_for_training(self.config, self.device)
        
        print(f"Model created with {count_parameters(self.model):,} parameters")
        print(f"Using device: {self.device}")
        
        # Optimizer and scheduler
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.scheduler = MultiStepLR(
            self.optimizer,
            milestones=self.config.lr_schedule_steps,
            gamma=self.config.lr_schedule_gamma,
        )
        
        # Mixed precision training components
        self.use_amp = self.config.use_amp and self.device.startswith("cuda")
        if self.use_amp:
            self.scaler = GradScaler('cuda')
            print("Mixed precision training (AMP) enabled")
        else:
            self.scaler = None
        
        # Replay buffer with pre-allocated arrays
        self.replay_buffer = ReplayBuffer(
            self.config.buffer_size,
            board_shape=(self.config.num_planes, self.config.board_height, self.config.board_width),
            policy_size=self.config.policy_size,
        )
        
        # Self-play manager
        self.self_play = SelfPlayManager(self.model, self.config)
        
        # Training state
        self.iteration = 0
        self.total_games = 0
        self.total_examples = 0
        self.train_steps = 0
        
        # Logging
        self.history: Dict[str, List] = {
            'iteration': [],
            'policy_loss': [],
            'value_loss': [],
            'entropy_loss': [],
            'total_loss': [],
            'games': [],
            'examples': [],
            'lr': [],
        }
        
        # Create directories
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        os.makedirs(self.config.log_dir, exist_ok=True)
    
    def train(self, num_iterations: int = 100, resume: bool = False):
        """
        Main training loop.
        
        Args:
            num_iterations: Number of training iterations
            resume: Whether to resume from latest checkpoint
        """
        if resume:
            self._load_latest_checkpoint()
        
        start_iter = self.iteration
        print(f"\nStarting training from iteration {start_iter}")
        print(f"Config: {self.config.num_simulations} sims, "
              f"{self.config.games_per_iteration} games/iter, "
              f"batch size {self.config.batch_size}")
        print("-" * 60)
        
        for i in range(start_iter, start_iter + num_iterations):
            self.iteration = i
            iter_start = time.time()
            
            print(f"\n=== Iteration {i} ===")
            
            # Phase 1: Self-play
            print("Phase 1: Self-play...")
            self.model.eval()
            examples = self.self_play.play_games(self.config.games_per_iteration)
            self.replay_buffer.add_batch(examples)
            
            games_this_iter = self.config.games_per_iteration
            self.total_games += games_this_iter
            self.total_examples += len(examples)
            
            print(f"  Generated {len(examples)} examples from {games_this_iter} games")
            print(f"  Buffer size: {len(self.replay_buffer)}/{self.config.buffer_size}")
            
            # Phase 2: Training
            if self.replay_buffer.is_ready(self.config.min_buffer_size):
                print("Phase 2: Training...")
                self.model.train()
                
                # Train for multiple epochs on the buffer for better sample efficiency
                num_epochs = getattr(self.config, 'epochs_per_iteration', 3)
                num_batches_per_epoch = max(1, len(examples) // self.config.batch_size)
                
                all_metrics = []
                for _ in range(num_epochs):
                    epoch_metrics = self._train_epoch(num_batches_per_epoch)
                    all_metrics.append(epoch_metrics)
                
                # Average metrics across epochs
                metrics = {
                    key: sum(m[key] for m in all_metrics) / len(all_metrics)
                    for key in all_metrics[0].keys()
                }
                
                print(f"  Trained {num_epochs} epochs × {num_batches_per_epoch} batches")
                print(f"  Policy loss: {metrics['policy_loss']:.4f}")
                print(f"  Value loss: {metrics['value_loss']:.4f}")
                print(f"  Entropy: {metrics['entropy_loss']:.4f}")
                print(f"  Total loss: {metrics['total_loss']:.4f}")
                
                # Update self-play model
                self.self_play.update_model(self.model)
                
                # Step scheduler
                self.scheduler.step()
                
                # Log metrics
                self._log_metrics(metrics, games_this_iter, len(examples))
            else:
                print(f"Phase 2: Skipped (need {self.config.min_buffer_size} examples, "
                      f"have {len(self.replay_buffer)})")
            
            # Checkpointing
            if (i + 1) % self.config.checkpoint_interval == 0:
                self._save_checkpoint()
            
            iter_time = time.time() - iter_start
            print(f"Iteration time: {iter_time:.1f}s")
        
        # Final checkpoint
        self._save_checkpoint()
        print("\nTraining complete!")
    
    def _train_epoch(self, num_batches: int) -> Dict[str, float]:
        """
        Train for one epoch on replay buffer samples.
        
        Uses mixed precision training (AMP) when available for ~2x speedup.
        Includes entropy regularization for better exploration.
        
        Args:
            num_batches: Number of batches to train on
        
        Returns:
            Dictionary of average metrics
        """
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy_loss = 0.0
        total_loss = 0.0
        
        for _ in range(num_batches):
            # Sample batch (with optional augmentation)
            if self.config.use_augmentation:
                boards, policies, outcomes = self.replay_buffer.sample_with_augmentation(
                    self.config.batch_size
                )
            else:
                boards, policies, outcomes = self.replay_buffer.sample(self.config.batch_size)
            
            # Convert to tensors
            boards_t = torch.from_numpy(boards).to(self.device)
            policies_t = torch.from_numpy(policies).to(self.device)
            outcomes_t = torch.from_numpy(outcomes).to(self.device).unsqueeze(1)
            
            # Forward pass with optional mixed precision
            if self.use_amp:
                with autocast('cuda'):
                    policy_logits, values = self.model(boards_t)
                    
                    # Policy loss: cross-entropy with MCTS policy
                    policy_loss = self._policy_loss(policy_logits, policies_t)
                    
                    # Value loss: MSE with game outcome
                    value_loss = F.mse_loss(values, outcomes_t)
                    
                    # Entropy regularization: encourage exploration
                    entropy_loss = self._entropy_loss(policy_logits)
                    
                    # Combined loss with entropy bonus
                    loss = policy_loss + value_loss - self.config.entropy_weight * entropy_loss
                
                # Backward pass with gradient scaling
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                
                # Gradient clipping (unscale first for proper norm computation)
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # Standard precision training
                policy_logits, values = self.model(boards_t)
                
                # Policy loss: cross-entropy with MCTS policy
                policy_loss = self._policy_loss(policy_logits, policies_t)
                
                # Value loss: MSE with game outcome
                value_loss = F.mse_loss(values, outcomes_t)
                
                # Entropy regularization
                entropy_loss = self._entropy_loss(policy_logits)
                
                # Combined loss with entropy bonus
                loss = policy_loss + value_loss - self.config.entropy_weight * entropy_loss
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                self.optimizer.step()
            
            self.train_steps += 1
            
            # Accumulate metrics
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_entropy_loss += entropy_loss.item()
            total_loss += loss.item()
        
        return {
            'policy_loss': total_policy_loss / num_batches,
            'value_loss': total_value_loss / num_batches,
            'entropy_loss': total_entropy_loss / num_batches,
            'total_loss': total_loss / num_batches,
        }
    
    def _policy_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute policy loss.
        
        Uses cross-entropy between network output and MCTS policy.
        The target is a probability distribution, so we use KL divergence.
        """
        # Log-softmax of predictions
        log_probs = F.log_softmax(logits, dim=1)
        
        # Cross-entropy with target distribution
        # This is equivalent to KL divergence + constant
        loss = -torch.sum(target * log_probs, dim=1).mean()
        
        return loss
    
    def _entropy_loss(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Compute entropy of the policy distribution.
        
        Higher entropy = more exploration. We return positive entropy
        so it can be subtracted from the loss to encourage exploration.
        """
        probs = F.softmax(logits, dim=1)
        log_probs = F.log_softmax(logits, dim=1)
        
        # Entropy = -sum(p * log(p))
        entropy = -torch.sum(probs * log_probs, dim=1).mean()
        
        return entropy
    
    def _log_metrics(self, metrics: Dict[str, float], games: int, examples: int):
        # Log training metrics.
        self.history['iteration'].append(self.iteration)
        self.history['policy_loss'].append(metrics['policy_loss'])
        self.history['value_loss'].append(metrics['value_loss'])
        self.history['entropy_loss'].append(metrics.get('entropy_loss', 0.0))
        self.history['total_loss'].append(metrics['total_loss'])
        self.history['games'].append(games)
        self.history['examples'].append(examples)
        self.history['lr'].append(self.optimizer.param_groups[0]['lr'])
    
    def _save_checkpoint(self):
        # Save training checkpoint.
        checkpoint = {
            'iteration': self.iteration,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'total_games': self.total_games,
            'total_examples': self.total_examples,
            'train_steps': self.train_steps,
            'config': vars(self.config),
            'history': self.history,
        }
        
        path = os.path.join(
            self.config.checkpoint_dir,
            f"checkpoint_{self.iteration:04d}.pt"
        )
        torch.save(checkpoint, path)
        print(f"Saved checkpoint: {path}")
        
        # Also save as 'latest'
        latest_path = os.path.join(self.config.checkpoint_dir, "checkpoint_latest.pt")
        torch.save(checkpoint, latest_path)

        # Save replay buffer so training can resume with populated buffer
        buffer_path = os.path.join(self.config.checkpoint_dir, "replay_buffer.pkl")
        self.replay_buffer.save(buffer_path)

        # Save history to JSON
        history_path = os.path.join(self.config.log_dir, "history.json")
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def _load_latest_checkpoint(self):
        # Load the most recent checkpoint.
        latest_path = os.path.join(self.config.checkpoint_dir, "checkpoint_latest.pt")
        
        if not os.path.exists(latest_path):
            print("No checkpoint found, starting fresh")
            return
        
        print(f"Loading checkpoint: {latest_path}")
        checkpoint = torch.load(latest_path, map_location=self.device)

        self._load_checkpoint_into_trainer(checkpoint, load_optimizer=True)
        self.iteration = checkpoint['iteration'] + 1
        self.total_games = checkpoint['total_games']
        self.total_examples = checkpoint['total_examples']
        self.train_steps = checkpoint['train_steps']
        self.history = checkpoint.get('history', self.history)
        
        # Update self-play with loaded model
        self.self_play.update_model(self.model)
        
        # Load replay buffer if available
        buffer_path = os.path.join(self.config.checkpoint_dir, "replay_buffer.pkl")
        if os.path.exists(buffer_path):
            try:
                self.replay_buffer.load(buffer_path)
                print(f"Loaded replay buffer with {len(self.replay_buffer)} examples")
            except Exception as e:
                print(f"Warning: Could not load replay buffer: {e}")
                print("Continuing with empty buffer")

    def _try_load_replay_buffer(self, buffer_path: str) -> bool:
        # Best-effort replay buffer load. Returns True if loaded.
        if not buffer_path or not os.path.exists(buffer_path):
            return False
        try:
            self.replay_buffer.load(buffer_path)
            print(f"Loaded replay buffer with {len(self.replay_buffer)} examples")
            return True
        except Exception as e:
            print(f"Warning: Could not load replay buffer from {buffer_path}: {e}")
            print("Continuing with empty buffer")
            return False

    def _load_checkpoint_into_trainer(self, checkpoint: dict, load_optimizer: bool) -> None:
        # Load a checkpoint dict into this trainer, rebuilding model if needed.
        # Update architecture-related config from checkpoint (if available)
        ckpt_cfg = checkpoint.get("config")
        if isinstance(ckpt_cfg, dict):
            for key in (
                "board_width",
                "board_height",
                "num_planes",
                "num_channels",
                "num_res_blocks",
                "policy_size",
            ):
                if key in ckpt_cfg:
                    setattr(self.config, key, ckpt_cfg[key])

        # Recreate model to match checkpoint architecture, then load weights
        self.model = create_network_for_training(self.config, self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)

        # Recreate optimizer/scheduler to match new parameter set
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.scheduler = MultiStepLR(
            self.optimizer,
            milestones=self.config.lr_schedule_steps,
            gamma=self.config.lr_schedule_gamma,
        )
        
        # Reinitialize AMP scaler if needed
        if self.use_amp:
            self.scaler = GradScaler('cuda')

        if load_optimizer:
            # Best-effort: optimizer state can fail to load if hyperparams differ
            if "optimizer_state_dict" in checkpoint:
                try:
                    self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                except Exception as e:
                    print(f"Warning: Could not load optimizer state: {e}")
            if "scheduler_state_dict" in checkpoint:
                try:
                    self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                except Exception as e:
                    print(f"Warning: Could not load scheduler state: {e}")

        # Recreate replay buffer with correct dimensions
        self.replay_buffer = ReplayBuffer(
            self.config.buffer_size,
            board_shape=(self.config.num_planes, self.config.board_height, self.config.board_width),
            policy_size=self.config.policy_size,
        )

        # Recreate self-play manager to ensure it sees the new model/config
        self.self_play = SelfPlayManager(self.model, self.config)
    
    def load_model(self, path: str):
        """Load model weights from a checkpoint file.

        Used by the UI's "Continue training" flow.
        In addition to weights, we also best-effort load the persisted replay buffer
        (saved as 'replay_buffer.pkl' next to checkpoints) so training resumes with a
        populated buffer.
        """
        checkpoint = torch.load(path, map_location=self.device)

        # For UI "continue training", we typically want the architecture from the checkpoint,
        # but keep current training hyperparameters (lr, batch size, etc.) from self.config.
        self._load_checkpoint_into_trainer(checkpoint, load_optimizer=False)

        # Restore counters/history if present (safe defaults if missing).
        if isinstance(checkpoint.get("iteration"), int):
            self.iteration = checkpoint["iteration"] + 1
        if isinstance(checkpoint.get("total_games"), int):
            self.total_games = checkpoint["total_games"]
        if isinstance(checkpoint.get("total_examples"), int):
            self.total_examples = checkpoint["total_examples"]
        if isinstance(checkpoint.get("train_steps"), int):
            self.train_steps = checkpoint["train_steps"]
        if isinstance(checkpoint.get("history"), dict):
            self.history = checkpoint["history"]

        # If the checkpoint was chosen from a different folder, continue saving/loading
        # auxiliary artifacts (latest checkpoint, replay buffer) in that same directory.
        ckpt_dir = os.path.dirname(os.path.abspath(path))
        if ckpt_dir:
            self.config.checkpoint_dir = ckpt_dir
            os.makedirs(self.config.checkpoint_dir, exist_ok=True)

        # Update self-play with loaded model
        try:
            self.self_play.update_model(self.model)
        except Exception:
            pass

        # Best-effort: load replay buffer stored alongside checkpoints.
        buffer_path = os.path.join(self.config.checkpoint_dir, "replay_buffer.pkl")
        self._try_load_replay_buffer(buffer_path)

        print(f"Loaded model from {path}")
        print(f"Model has {count_parameters(self.model):,} parameters")
    
    def save_model(self, path: str):
        """Save just the model weights."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': vars(self.config),
        }, path)
        print(f"Saved model to {path}")
    
    def get_model(self) -> BetaZeroNet:
        """Get the current model."""
        return self.model


def train_alphazero(
    config: Optional[TrainingConfig] = None,
    num_iterations: int = 100,
    resume: bool = False,
) -> BetaZeroTrainer:
    """
    Convenience function to run BetaZero training.
    
    Args:
        config: Training configuration
        num_iterations: Number of training iterations
        resume: Whether to resume from checkpoint
    
    Returns:
        Trained BetaZeroTrainer instance
    """
    trainer = BetaZeroTrainer(config)
    trainer.train(num_iterations, resume)
    return trainer
