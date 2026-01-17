# Self-play game generation using C++ MCTS engine.

import numpy as np
import torch
from typing import List, Optional
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import threading
import time
import re

# Import C++ modules
import GameEnginePython as ge

from .config import TrainingConfig


@dataclass
class TrainingExample:
    """Single training example from self-play."""
    board_planes: np.ndarray   # Shape: (num_planes, H, W)
    policy: np.ndarray         # Shape: (policy_size,)
    outcome: float             # -1, 0, or 1


class OptimizedNeuralNetworkEvaluator:
    """
    Highly optimized neural network evaluator for MCTS.
    
    Optimizations:
    - Pre-allocated CUDA tensors to avoid repeated allocations
    - Pinned memory for faster CPU-GPU transfers
    - Batched inference with minimal Python overhead
    - Cached softmax computation
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        device: str = "cpu",
        policy_size: int = 430,
        max_batch_size: int = 64,
        use_amp: bool = True,
        num_planes: int = 13,
        board_height: int = 6,
        board_width: int = 5,
    ):
        self.model = model
        self.policy_size = policy_size
        self.max_batch_size = max_batch_size
        self.num_planes = num_planes
        self.board_height = board_height
        self.board_width = board_width
        
        # Detect actual model device to avoid mismatches
        try:
            model_device = str(next(model.parameters()).device)
        except StopIteration:
            model_device = device
        
        # Use model's actual device if different from requested
        if model_device != device:
            device = model_device
        
        self.device = device
        self.use_amp = use_amp and device.startswith("cuda")
        self.model.eval()
        
        # Use pinned memory for faster CPU->GPU transfers
        # Must be set before _init_batch_tensor call
        self._use_pinned_memory = device.startswith("cuda")
        
        # Pre-allocate tensors for batched inference
        self._batch_tensor = None
        self._batch_buffer = None
        self._init_batch_tensor(max_batch_size, num_planes, board_height, board_width)
        
        # Statistics
        self.num_calls = 0
        self.total_positions = 0
        self.total_time = 0.0
        self._lock = threading.Lock()
        
        # Pre-compute softmax temperature (for numerical stability)
        self._softmax_temp = 1.0
    
    def _init_batch_tensor(self, batch_size: int, num_planes: int, height: int, width: int):
        # Initialize pre-allocated batch tensor.
        self._batch_buffer = torch.zeros(
            batch_size, num_planes, height, width,
            dtype=torch.float32,
            pin_memory=self._use_pinned_memory
        )
        
        # GPU tensor for inference
        if self.device.startswith("cuda"):
            self._batch_tensor = torch.zeros(
                batch_size, num_planes, height, width,
                dtype=torch.float32,
                device=self.device
            )
    
    def __call__(
        self,
        boards: List[np.ndarray],
        move_indices_list: List[List[int]],
    ) -> List[dict]:
        """
        Evaluate positions for MCTS with optimized batching.
        
        Args:
            boards: List of (num_planes, H, W) numpy arrays
            move_indices_list: List of pre-encoded move indices for each position
        
        Returns:
            List of dicts with 'value' and 'policy' keys
        """
        start_time = time.perf_counter()
        batch_size = len(boards)
        
        if batch_size == 0:
            return []
        
        # Efficient batch tensor construction
        if batch_size <= self.max_batch_size and self._batch_buffer is not None:
            # Use pre-allocated buffer
            for i, board in enumerate(boards):
                self._batch_buffer[i] = torch.from_numpy(board)
            
            if self.device.startswith("cuda"):
                # Async copy to GPU
                self._batch_tensor[:batch_size].copy_(
                    self._batch_buffer[:batch_size], 
                    non_blocking=True
                )
                batch_tensor = self._batch_tensor[:batch_size]
            else:
                batch_tensor = self._batch_buffer[:batch_size]
        else:
            # Fallback for larger batches
            batch = np.stack(boards, axis=0)
            batch_tensor = torch.from_numpy(batch).float().to(self.device)
        
        # Run inference with optional mixed precision
        with torch.no_grad():
            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    policy_logits, values = self.model(batch_tensor)
            else:
                policy_logits, values = self.model(batch_tensor)
        
        # Convert to numpy (use float32 for compatibility)
        policy_logits = policy_logits.float().cpu().numpy()
        values = values.float().cpu().numpy().flatten()
        
        # Build results with vectorized softmax
        results = []
        for i, move_indices in enumerate(move_indices_list):
            num_moves = len(move_indices)
            
            if num_moves == 0:
                results.append({'value': 0.0, 'policy': []})
                continue
            
            # Get logits for legal moves and compute softmax
            legal_logits = policy_logits[i, move_indices]
            legal_probs = self._fast_softmax(legal_logits)
            
            results.append({
                'value': float(values[i]),
                'policy': legal_probs.tolist()
            })
        
        # Update stats
        elapsed = time.perf_counter() - start_time
        with self._lock:
            self.num_calls += 1
            self.total_positions += batch_size
            self.total_time += elapsed
        
        return results
    
    @staticmethod
    def _fast_softmax(x: np.ndarray) -> np.ndarray:
        # Optimized numerically stable softmax.
        x = x - x.max()
        exp_x = np.exp(x, dtype=np.float32)
        return exp_x / (exp_x.sum() + 1e-10)
    
    def get_stats(self) -> dict:
        # Get evaluation statistics.
        with self._lock:
            if self.num_calls == 0:
                return {'calls': 0, 'positions': 0, 'time': 0, 'pos_per_sec': 0}
            return {
                'calls': self.num_calls,
                'positions': self.total_positions,
                'time': self.total_time,
                'pos_per_sec': self.total_positions / max(self.total_time, 0.001),
            }
    
    def reset_stats(self):
        # Reset evaluation statistics.
        with self._lock:
            self.num_calls = 0
            self.total_positions = 0
            self.total_time = 0.0
    
    def update_model(self, model: torch.nn.Module):
        # Update the model without recreating the evaluator.
        self.model = model
        self.model.eval()


# Alias for backwards compatibility
NeuralNetworkEvaluator = OptimizedNeuralNetworkEvaluator


class SelfPlayWorkerPool:
    """
    Pool of reusable C++ SelfPlayWorker objects.
    
    Avoids the overhead of creating/destroying workers for each game.
    Workers are thread-local to avoid contention.
    """
    
    def __init__(self, config: TrainingConfig, evaluator: OptimizedNeuralNetworkEvaluator):
        self.config = config
        self.evaluator = evaluator
        self._local = threading.local()
        self._workers_created = 0
        self._lock = threading.Lock()
    
    def get_worker(self) -> ge.SelfPlayWorker:
        # Get or create a worker for the current thread.
        if not hasattr(self._local, 'worker'):
            mcts_config = self.config.get_mcts_config()
            self._local.worker = ge.SelfPlayWorker(mcts_config)
            self._local.worker.set_eval_callback(self.evaluator)
            with self._lock:
                self._workers_created += 1
        return self._local.worker
    
    def update_evaluator(self, evaluator: OptimizedNeuralNetworkEvaluator):
        # Update the evaluator for all workers (requires resetting workers).
        self.evaluator = evaluator
        # Clear thread-local workers so they get recreated with new evaluator
        self._local = threading.local()


class SelfPlayManager:
    """
    Manages self-play game generation with optimized parallelism.
    
    Uses C++ MCTS engine with PyTorch neural network.
    Implements efficient parallel game execution with:
    - Reusable SelfPlayWorker objects
    - Shared batched evaluator across all games
    - True aggregation of NN requests for maximum GPU utilization
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        config: TrainingConfig,
    ):
        self.model = model
        self.config = config
        self.device = config.device
        
        # Create optimized evaluator with larger batch buffer for parallel games
        self.evaluator = OptimizedNeuralNetworkEvaluator(
            model=model,
            device=self.device,
            policy_size=config.policy_size,
            max_batch_size=config.mcts_batch_size * config.num_parallel_games * 2,
            use_amp=config.use_amp,
            num_planes=config.num_planes,
            board_height=config.board_height,
            board_width=config.board_width,
        )
        
        # Create worker pool for reusing C++ workers
        self._worker_pool = SelfPlayWorkerPool(config, self.evaluator)
        
        # Pre-allocate result storage for parallel games
        self._result_lock = threading.Lock()
        
        # Statistics
        self.games_played = 0
        self.total_moves = 0
        self.total_examples = 0

        # Outcome statistics (useful for UI/training progress reporting)
        self.white_wins = 0
        self.black_wins = 0
        self.draws = 0
        self.draw_reasons: dict[str, int] = {}
    
    def play_game(self) -> List[TrainingExample]:
        """
        Play a single self-play game using a reusable worker.
        
        Returns:
            List of training examples from the game
        """
        # Get reusable worker from pool
        worker = self._worker_pool.get_worker()
        
        # Play game
        result = worker.play_game()
        
        # Convert C++ examples to Python format
        examples = self._convert_examples(result)
        
        # Update stats (thread-safe)
        with self._result_lock:
            self.games_played += 1
            self.total_moves += result.num_moves
            self.total_examples += len(examples)

            # Winner encoding from engine bindings: 1=white, -1=black, 0=draw
            winner = getattr(result, "winner", 0)
            if winner == 1:
                self.white_wins += 1
            elif winner == -1:
                self.black_wins += 1
            else:
                self.draws += 1
                reason_obj = getattr(result, "draw_reason", None)
                if reason_obj is None:
                    reason = "Unknown"
                else:
                    raw_name = getattr(reason_obj, "name", None) or str(reason_obj)
                    reason = self._format_draw_reason(raw_name)
                self.draw_reasons[reason] = self.draw_reasons.get(reason, 0) + 1
        
        return examples

    @staticmethod
    def _format_draw_reason(raw_name: str) -> str:
        # Format engine draw reason into a human-friendly string.
        name = (raw_name or "").strip()
        # pybind enums often stringify as "DrawReason.X".
        if name.startswith("DrawReason."):
            name = name.split(".", 1)[1]

        # Known reasons (use friendly phrasing)
        known = {
            "ThreefoldRepetition": "Threefold repetition",
            "FiftyMoveRule": "Fifty-move rule",
            "StalemateOrOther": "Stalemate or other",
        }
        if name in known:
            return known[name]

        # Generic CamelCase -> words
        spaced = re.sub(r"(?<!^)([A-Z])", r" \1", name).strip()
        return spaced or "Unknown"

    def reset_outcome_stats(self):
        # Reset win/draw counts for the next batch of games.
        with self._result_lock:
            self.white_wins = 0
            self.black_wins = 0
            self.draws = 0
            self.draw_reasons = {}

    def get_outcome_stats(self) -> dict:
        # Get a snapshot of current win/draw stats.
        with self._result_lock:
            return {
                "white_wins": int(self.white_wins),
                "black_wins": int(self.black_wins),
                "draws": int(self.draws),
                "draw_reasons": dict(self.draw_reasons),
            }
    
    def _convert_examples(self, result) -> List[TrainingExample]:
        # Convert C++ GameResult to Python TrainingExample list.
        # Optional draw shaping: discourage repetition/50-move draws.
        # This keeps other draws (e.g. stalemate) neutral.
        draw_override: Optional[float] = None
        try:
            if getattr(result, "winner", None) == 0 and hasattr(result, "draw_reason"):
                if result.draw_reason == ge.DrawReason.ThreefoldRepetition:
                    draw_override = float(self.config.draw_penalty_threefold)
                elif result.draw_reason == ge.DrawReason.FiftyMoveRule:
                    draw_override = float(self.config.draw_penalty_fifty_move)
        except Exception:
            draw_override = None

        examples = []
        for cpp_ex in result.examples:
            # Board planes come as flat vector, reshape to (num_planes, H, W)
            planes = np.array(cpp_ex.board_planes, dtype=np.float32)
            planes = planes.reshape(
                self.config.num_planes, 
                self.config.board_height, 
                self.config.board_width
            )
            
            # Policy is full policy vector
            policy = np.array(cpp_ex.policy, dtype=np.float32)
            
            examples.append(TrainingExample(
                board_planes=planes,
                policy=policy,
                outcome=(draw_override if draw_override is not None else cpp_ex.outcome),
            ))
        
        return examples
    
    def play_games(self, num_games: int) -> List[TrainingExample]:
        """
        Play multiple self-play games with parallel execution.
        
        Uses thread pool for parallel game execution with:
        - Reusable worker objects
        - Shared batched evaluator
        
        Args:
            num_games: Number of games to play
        
        Returns:
            Combined list of training examples from all games
        """
        # Use parallel execution if configured
        if self.config.num_parallel_games > 1:
            return self._play_games_parallel(num_games)
        
        # Sequential fallback
        all_examples = []
        for i in range(num_games):
            examples = self.play_game()
            all_examples.extend(examples)
            
            if (i + 1) % 10 == 0:
                print(f"  Played {i + 1}/{num_games} games, "
                      f"{len(all_examples)} examples generated")
        
        return all_examples
    
    def _play_games_parallel(self, num_games: int) -> List[TrainingExample]:
        """
        Play games in parallel using thread pool with reusable workers.
        
        Args:
            num_games: Total number of games to play
        
        Returns:
            Combined list of training examples
        """
        # Pre-allocate result list with estimated capacity
        # Average ~30-60 examples per game
        all_examples = []
        games_completed = [0]
        last_report_time = [time.time()]
        
        def play_worker_game():
            try:
                examples = self.play_game()
                with self._result_lock:
                    all_examples.extend(examples)
                    games_completed[0] += 1
                    
                    # Report progress every 10 games or every 30 seconds
                    now = time.time()
                    if games_completed[0] % 10 == 0 or (now - last_report_time[0]) > 30:
                        print(f"  Played {games_completed[0]}/{num_games} games, "
                              f"{len(all_examples)} examples generated")
                        last_report_time[0] = now
            except Exception as e:
                print(f"Error in worker game: {e}")
                import traceback
                traceback.print_exc()
                raise
        
        # Use ThreadPoolExecutor with configurable parallelism
        num_workers = min(self.config.num_parallel_games, num_games)
        
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(play_worker_game) for _ in range(num_games)]
            
            # Wait for all games with proper exception handling
            for future in futures:
                try:
                    future.result()
                except Exception as e:
                    print(f"Game failed: {e}")
        
        return all_examples
    
    def update_model(self, model: torch.nn.Module):
        # Update the neural network model used for evaluation.
        self.model = model
        # Update evaluator in place rather than recreating
        self.evaluator.update_model(model)
        # Update worker pool's evaluator reference
        self._worker_pool.update_evaluator(self.evaluator)
    
    def get_stats(self) -> dict:
        # Get self-play statistics.
        eval_stats = self.evaluator.get_stats()
        return {
            'games_played': self.games_played,
            'total_moves': self.total_moves,
            'total_examples': self.total_examples,
            'avg_moves_per_game': self.total_moves / max(self.games_played, 1),
            'evaluator': eval_stats,
        }
    
    def reset_stats(self):
        # Reset all statistics.
        self.games_played = 0
        self.total_moves = 0
        self.total_examples = 0
        self.evaluator.reset_stats()
