from __future__ import annotations

from dataclasses import dataclass

from PySide6 import QtCore, QtGui, QtWidgets

from .engine_adapter import (
    GameAdapter,
    Square,
    PIECE_KING,
    PIECE_QUEEN,
    PIECE_ROOK,
    PIECE_BISHOP,
    PIECE_KNIGHT,
    PIECE_PAWN,
    PIECE_COLOR_BIT,
)
import GameEnginePython as ge


@dataclass(frozen=True)
class ClickedSquare:
    square: Square


class BoardWidget(QtWidgets.QWidget):
    squareClicked = QtCore.Signal(object)  # ClickedSquare

    def __init__(self, game: GameAdapter, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._game = game
        self._selected: Square | None = None
        self._legal_destinations: set[tuple[int, int]] = set()

        self._grid = QtWidgets.QGridLayout(self)
        self._grid.setSpacing(0)
        self._grid.setContentsMargins(0, 0, 0, 0)

        self._buttons: dict[tuple[int, int], QtWidgets.QPushButton] = {}

        # Create as (row=y, col=x) with y=0 at top.
        for y in range(self._game.height):
            for x in range(self._game.width):
                btn = QtWidgets.QPushButton(self)
                btn.setFixedSize(72, 72)
                btn.setFocusPolicy(QtCore.Qt.NoFocus)
                font = btn.font()
                font.setPointSize(28)
                btn.setFont(font)

                btn.clicked.connect(self._make_click_handler(x, y))

                self._buttons[(x, y)] = btn
                self._grid.addWidget(btn, y, x)

        self.refresh()

    def set_selected(self, square: Square | None) -> None:
        self._selected = square
        self._apply_styles()

    def set_legal_destinations(self, squares: set[Square]) -> None:
        self._legal_destinations = {(sq.x, sq.y) for sq in squares}
        self._apply_styles()

    def clear_legal_destinations(self) -> None:
        self._legal_destinations.clear()
        self._apply_styles()

    def selected(self) -> Square | None:
        return self._selected

    def refresh(self) -> None:
        for y in range(self._game.height):
            for x in range(self._game.width):
                btn = self._buttons[(x, y)]
                btn.setText(self._piece_text_at(x, y))
        self._apply_styles()

    def _make_click_handler(self, x: int, y: int):
        def handler() -> None:
            self.squareClicked.emit(ClickedSquare(Square(x=x, y=y)))

        return handler

    def _piece_text_at(self, x: int, y: int) -> str:
        sq = Square(x=x, y=y)
        if not self._game.has_piece(sq):
            return ""

        piece_code = self._game.get_piece_code(sq)
        is_black = (piece_code & PIECE_COLOR_BIT) != 0
        piece_type = self._game.get_piece_type(sq)

        # Unicode chess symbols as a lightweight placeholder.
        if not is_black:  # White
            symbols = {
                PIECE_KING: "♔",
                PIECE_QUEEN: "♕",
                PIECE_ROOK: "♖",
                PIECE_BISHOP: "♗",
                PIECE_KNIGHT: "♘",
                PIECE_PAWN: "♙",
            }
        else:  # Black
            symbols = {
                PIECE_KING: "♚",
                PIECE_QUEEN: "♛",
                PIECE_ROOK: "♜",
                PIECE_BISHOP: "♝",
                PIECE_KNIGHT: "♞",
                PIECE_PAWN: "♟",
            }
        return symbols.get(piece_type, "?")

    def _apply_styles(self) -> None:
        highlight_color = self.palette().color(QtGui.QPalette.Highlight).name()
        for y in range(self._game.height):
            for x in range(self._game.width):
                btn = self._buttons[(x, y)]
                is_light = (x + y) % 2 == 0

                base_color = QtGui.QColor(QtCore.Qt.lightGray if is_light else QtCore.Qt.gray)
                border = "2px solid transparent"

                if (x, y) in self._legal_destinations:
                    border = f"3px solid {highlight_color}"

                if self._selected is not None and self._selected.x == x and self._selected.y == y:
                    border = "3px solid black"

                btn.setStyleSheet(
                    "QPushButton {"
                    f"background-color: {base_color.name()};"
                    f"border: {border};"
                    "}"
                )
