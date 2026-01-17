"""Utilities for using trained BetaZero models."""

import numpy as np
import torch
from typing import Optional, Tuple, List

import GameEnginePython as ge

from .config import TrainingConfig
from .network import BetaZeroNet, create_network
from .self_play import NeuralNetworkEvaluator


class BetaZeroPlayer:
    """
    Use a trained BetaZero model to play chess.
    
    Provides a simple interface for getting the best move
    from any game position.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        config: Optional[TrainingConfig] = None,
        device: str = "cpu",
        num_simulations: int = 200,
    ):
        """
        Initialize player.
        
        Args:
            model_path: Path to model checkpoint (creates new model if None)
            config: Training config (inferred from checkpoint if None)
            device: Device for inference
            num_simulations: MCTS simulations per move
        """
        self.device = device
        self.num_simulations = num_simulations
        
        # Load or create model
        if model_path is not None:
            self.model, self.config = self._load_model(model_path, device)
        else:
            self.config = config or TrainingConfig()
            # For UI use we avoid JIT to keep CPU/CUDA behavior aligned.
            self.model = create_network(self.config, device, use_jit=False)
        
        self.model.eval()
        
        # Create evaluator
        self.evaluator = NeuralNetworkEvaluator(
            model=self.model,
            device=self.device,
            policy_size=self.config.policy_size,
            num_planes=self.config.num_planes,
            board_height=self.config.board_height,
            board_width=self.config.board_width,
        )
        
        # MCTS config
        self.mcts_config = ge.MCTSConfig()
        self.mcts_config.num_simulations = num_simulations
        self.mcts_config.cpuct = self.config.cpuct
        self.mcts_config.temperature = 0.01  # Low temperature for best play
        self.mcts_config.add_noise = False   # No exploration noise during play
        self.mcts_config.batch_size = 1
    
    def _load_model(
        self,
        path: str,
        device: str,
    ) -> Tuple[BetaZeroNet, TrainingConfig]:
        # Load model and config from a training checkpoint.
        # Load checkpoint onto the requested device
        checkpoint = torch.load(path, map_location=device)

        # Reconstruct config
        config_dict = checkpoint.get("config", {})
        config = TrainingConfig(
            **{k: v for k, v in config_dict.items() if hasattr(TrainingConfig, k)}
        )

        # Create non-JIT model matching the training architecture.
        # We deliberately avoid TorchScript here because tracing introduced
        # noticeable CPU/CUDA policy discrepancies for the same checkpoint.
        model = create_network(config, device, use_jit=False)
        model.load_state_dict(checkpoint["model_state_dict"])

        return model, config
    
    def get_best_move(self, game: ge.Game) -> Tuple[ge.CompactMove, List[float]]:
        """
        Get the best move for the current position.
        
        Args:
            game: Current game state
        
        Returns:
            Tuple of (best_move, visit_distribution)
        """
        # Create MCTS instance
        search = ge.MCTS(self.mcts_config)
        search.set_eval_callback(self.evaluator)
        
        # Run search
        visit_dist = search.search(game)
        
        if not visit_dist:
            raise ValueError("No legal moves available")
        
        # Get legal moves
        legal_moves = search.get_legal_moves()
        
        # Select best move (argmax since temperature is low)
        best_idx = np.argmax(visit_dist)
        best_move = legal_moves[best_idx]
        
        return best_move, visit_dist
    
    def evaluate_position(self, game: ge.Game) -> Tuple[float, List[float]]:
        """
        Evaluate a position without full MCTS search.
        
        Uses just the neural network (no tree search).
        
        Args:
            game: Current game state
        
        Returns:
            Tuple of (value, policy) where policy is over legal moves
        """
        # Get board tensor directly from the engine (13 planes, no knights)
        board_np = game.get_board_planes_f32()
        board_tensor = torch.from_numpy(board_np).float().unsqueeze(0).to(self.device)

        # Run network and return only the scalar value. The evaluation bar
        # does not need a per-move policy distribution.
        with torch.no_grad():
            _, value = self.model(board_tensor)

        return float(value[0, 0].cpu()), []
    
    def _board_to_numpy(self, board: ge.Board, game: ge.Game = None) -> np.ndarray:
        """Convert C++ Board to numpy array with 13 planes.
        
        Planes (no knights in this variant):
        - 0-4: White pieces (king, queen, rook, bishop, pawn)
        - 5-9: Black pieces
        - 10: Side-to-move (1 if White, 0 if Black)
        - 11: Repetition count (0 = first, 0.5 = once before, 1 = twice+)
        - 12: Halfmove clock normalized (0-1)
        """
        planes = np.zeros((self.config.num_planes, self.config.board_height, self.config.board_width), 
                          dtype=np.float32)
        
        PIECE_TYPE_MAP = [0, 1, 2, 3, -1, 4]  # -1 for knight (should not occur)
        
        for y in range(self.config.board_height):
            for x in range(self.config.board_width):
                piece = board.get_piece_code(x, y) if board else 0  # Fallback if board is None
                if piece != 0:  # PIECE_NONE
                    original_type = (piece & 0x07) - 1  # 0-5
                    is_black = (piece & 0x08) != 0
                    
                    # Map piece type (skip knight)
                    mapped_type = PIECE_TYPE_MAP[original_type]
                    if mapped_type < 0:
                        continue  # Skip knight pieces
                    
                    plane_idx = mapped_type + (5 if is_black else 0)
                    planes[plane_idx, y, x] = 1.0
        
        # Side-to-move plane (plane 10)
        if self.config.num_planes >= 11 and game is not None:
            turn_color = game.get_turn_color()
            planes[10, :, :] = 1.0 if int(turn_color) == 0 else 0.0
        
        # Repetition plane (plane 11) - set to 0 during inference
        # (would need position history to compute properly)
        if self.config.num_planes >= 12:
            planes[11, :, :] = 0.0
        
        # Halfmove clock plane (plane 12)
        if self.config.num_planes >= 13:
            halfmove_norm = min(board.halfmove_clock() / 100.0, 1.0)
            planes[12, :, :] = halfmove_norm

        return planes
    
    def _encode_move(self, move: ge.CompactMove) -> int:
        """Encode move to policy index."""
        from_sq = move.from_sq
        to_sq = move.to_sq
        promo_type = 0
        if move.flags & 0x02:  # FLAG_PROMOTION
            promo_type = max(0, min(3, move.extra - 2))
        
        return from_sq * 30 + to_sq + promo_type * 900
