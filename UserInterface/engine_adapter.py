from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import GameEnginePython as ge


class UiGameState(str, Enum):
    ONGOING = "Ongoing"
    DRAW = "Draw"
    WHITE_VICTORY = "WhiteVictory"
    BLACK_VICTORY = "BlackVictory"
    NOT_STARTED = "NotStarted"


@dataclass(frozen=True)
class Square:
    x: int
    y: int


# Piece type constants from the engine
PIECE_TYPE_MASK = 0x07
PIECE_COLOR_BIT = 0x08
PIECE_KING = 1
PIECE_QUEEN = 2
PIECE_ROOK = 3
PIECE_BISHOP = 4
PIECE_KNIGHT = 5
PIECE_PAWN = 6


class GameAdapter:
    """Small wrapper around GameEnginePython.Game.

    Uses the high-performance Game/Board API for improved MCTS speed.
    Keeping this isolated makes it easier to add AI/training modes later
    without leaking engine details all over the UI.
    """

    def __init__(self, default_rules: bool = True) -> None:
        # Game automatically includes all standard rules
        self._game = ge.Game(default_rules)
        self._game.start()
        # The engine only knows legal moves after expansion.
        self._game.expand()

    def _ensure_expanded(self) -> None:
        # Safe to call repeatedly; the engine will no-op once expanded.
        if not self._game.is_expanded():
            self._game.expand()

    @property
    def width(self) -> int:
        return ge.Game.board_width()

    @property
    def height(self) -> int:
        return ge.Game.board_height()

    @property
    def turn_color(self) -> ge.Color:
        return self._game.get_turn_color()

    def game_state(self) -> UiGameState:
        state = self._game.get_game_state()
        if state == ge.GameState.Ongoing:
            return UiGameState.ONGOING
        if state == ge.GameState.Draw:
            return UiGameState.DRAW
        if state == ge.GameState.WhiteVictory:
            return UiGameState.WHITE_VICTORY
        if state == ge.GameState.BlackVictory:
            return UiGameState.BLACK_VICTORY
        if state == ge.GameState.NotStarted:
            return UiGameState.NOT_STARTED
        return UiGameState.ONGOING

    def has_piece(self, sq: Square) -> bool:
        return bool(self._game.has_piece_at(sq.x, sq.y))

    def get_piece_code(self, sq: Square) -> int:
        """Return raw piece code at square (0 = empty)."""
        return self._game.get_piece_at(sq.x, sq.y)

    def get_piece_type(self, sq: Square) -> int:
        """Return piece type (1-6) at square."""
        code = self.get_piece_code(sq)
        return code & PIECE_TYPE_MASK

    def get_piece_color(self, sq: Square) -> ge.Color:
        """Return piece color at square."""
        code = self.get_piece_code(sq)
        return ge.Color.Black if (code & PIECE_COLOR_BIT) else ge.Color.White

    def is_valid_move(self, from_sq: Square, to_sq: Square) -> bool:
        self._ensure_expanded()
        return bool(
            self._game.is_valid_move(from_sq.x, from_sq.y, to_sq.x, to_sq.y)
        )

    def play_move(self, from_sq: Square, to_sq: Square) -> None:
        self._ensure_expanded()
        self._game.play_move(from_sq.x, from_sq.y, to_sq.x, to_sq.y)
        # After moving, the new node needs expansion for next-turn move queries.
        self._game.expand()

    def undo_last_move(self) -> None:
        self._game.undo_last_move()
        self._game.expand()

    def legal_destinations(self, from_sq: Square) -> set[Square]:
        """Return legal destination squares for a given origin.

        Uses engine expansion + isValidMove checks.
        """
        self._ensure_expanded()

        legal: set[Square] = set()
        for y in range(self.height):
            for x in range(self.width):
                if self._game.is_valid_move(from_sq.x, from_sq.y, x, y):
                    legal.add(Square(x=x, y=y))
        return legal

    def get_board_tensor(self):
        """Return board as numpy tensor for neural network input."""
        return self._game.get_board_planes_f32()

