"""Adapter for integrating AI player with the UI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple, List

import GameEnginePython as ge

from .engine_adapter import GameAdapter, Square


class AIPlayer:
    """
    Wrapper around the BetaZero player for UI integration.
    
    Handles loading models and getting AI moves.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        num_simulations: int = 200,
        device: str = "cpu",
    ):
        """
        Initialize AI player.
        
        Args:
            model_path: Path to model checkpoint file
            num_simulations: MCTS simulations per move
            device: Device for inference ('cpu' or 'cuda')
        """
        # Import here to avoid circular imports and allow lazy loading
        from AI.player import BetaZeroPlayer
        
        self._player = BetaZeroPlayer(
            model_path=model_path,
            device=device,
            num_simulations=num_simulations,
        )
    
    def get_best_move(self, game_adapter: GameAdapter) -> Tuple[Square, Square]:
        """
        Get the best move for the current position.
        
        Args:
            game_adapter: The game adapter with the current state
        
        Returns:
            Tuple of (from_square, to_square)
        """
        # Access the internal game object
        game = game_adapter._game
        
        # Get move from AI
        move, _ = self._player.get_best_move(game)
        
        # Convert CompactMove to squares
        board_width = ge.Game.board_width()
        from_x = move.from_sq % board_width
        from_y = move.from_sq // board_width
        to_x = move.to_sq % board_width
        to_y = move.to_sq // board_width
        
        return Square(x=from_x, y=from_y), Square(x=to_x, y=to_y)
    
    def evaluate_position(self, game_adapter: GameAdapter) -> float:
        """
        Evaluate the current position.
        
        Args:
            game_adapter: The game adapter with the current state
        
        Returns:
            Evaluation value from -1.0 (Black winning) to +1.0 (White winning)
        """
        # Access the internal game object
        game = game_adapter._game
        
        # Get evaluation from AI
        value, _ = self._player.evaluate_position(game)
        
        return value


def get_available_checkpoints(checkpoint_dir: str = "AI/model_weights") -> List[str]:
    """
    Get list of available model checkpoint files.
    
    Returns:
        List of checkpoint file paths
    """
    checkpoint_path = Path(checkpoint_dir)
    if not checkpoint_path.exists():
        return []
    
    checkpoints = []
    for f in checkpoint_path.glob("checkpoint_*.pt"):
        checkpoints.append(str(f))
    
    # Sort by name (which includes iteration number)
    checkpoints.sort()
    return checkpoints


def get_default_checkpoint() -> Optional[str]:
    """Get the latest checkpoint if available."""
    checkpoints = get_available_checkpoints()
    if not checkpoints:
        return None
    
    # Prefer 'latest' checkpoint
    for cp in checkpoints:
        if "latest" in cp:
            return cp
    
    # Otherwise return the last one
    return checkpoints[-1]
