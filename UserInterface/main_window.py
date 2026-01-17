from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from .board_widget import BoardWidget, ClickedSquare
from .engine_adapter import GameAdapter, Square, UiGameState


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ML_sak — Human vs Human")

        self._game = GameAdapter(default_rules=True)

        root = QtWidgets.QWidget(self)
        self.setCentralWidget(root)

        layout = QtWidgets.QVBoxLayout(root)

        header = QtWidgets.QHBoxLayout()
        layout.addLayout(header)

        self._turn_label = QtWidgets.QLabel(self)
        header.addWidget(self._turn_label)

        header.addStretch(1)

        self._new_game_btn = QtWidgets.QPushButton("New Game", self)
        self._new_game_btn.clicked.connect(self._on_new_game)
        header.addWidget(self._new_game_btn)

        self._undo_btn = QtWidgets.QPushButton("Undo", self)
        self._undo_btn.clicked.connect(self._on_undo)
        header.addWidget(self._undo_btn)

        self._board = BoardWidget(self._game, self)
        self._board.squareClicked.connect(self._on_square_clicked)
        layout.addWidget(self._board, alignment=QtCore.Qt.AlignHCenter)

        self._status_label = QtWidgets.QLabel(self)
        layout.addWidget(self._status_label)

        self._set_status("Click a piece, then a destination square.")
        self._refresh_labels()

    def _on_new_game(self) -> None:
        self._game = GameAdapter(default_rules=True)
        self._board.setParent(None)
        self._board.deleteLater()
        self._board = BoardWidget(self._game, self)
        self._board.squareClicked.connect(self._on_square_clicked)
        self.centralWidget().layout().insertWidget(1, self._board, alignment=QtCore.Qt.AlignHCenter)
        self._set_status("New game started.")
        self._refresh_labels()

    def _on_square_clicked(self, clicked: ClickedSquare) -> None:
        if self._game.game_state() != UiGameState.ONGOING:
            return

        sq = clicked.square
        selected = self._board.selected()

        if selected is None:
            if not self._game.has_piece(sq):
                self._set_status("Select a piece to move.")
                return
            piece_color = self._game.get_piece_color(sq)
            if piece_color != self._game.turn_color:
                self._set_status("It is not that side's turn.")
                return
            self._set_selection(sq)
            self._set_status("Select a destination square.")
            return

        if sq == selected:
            self._set_selection(None)
            self._set_status("Selection cleared.")
            return

        if self._game.is_valid_move(selected, sq):
            try:
                self._game.play_move(selected, sq)
            except Exception as ex:  # engine throws std::invalid_argument
                self._set_status(f"Move failed: {ex}")
                return

            self._board.set_selected(None)
            self._board.clear_legal_destinations()
            self._board.refresh()
            self._refresh_labels()
            return

        # If clicking another own piece, switch selection.
        if self._game.has_piece(sq):
            piece_color = self._game.get_piece_color(sq)
            if piece_color == self._game.turn_color:
                self._set_selection(sq)
                self._set_status("Select a destination square.")
                return

        self._set_status("Invalid move.")

    def _on_undo(self) -> None:
        try:
            self._game.undo_last_move()
        except Exception as ex:
            self._set_status(f"Undo failed: {ex}")
            return

        self._board.set_selected(None)
        self._board.clear_legal_destinations()
        self._board.refresh()
        self._refresh_labels()
        self._set_status("Undid last move.")

    def _set_selection(self, square: Square | None) -> None:
        self._board.set_selected(square)
        if square is None:
            self._board.clear_legal_destinations()
            return

        self._board.set_legal_destinations(self._game.legal_destinations(square))

    def _refresh_labels(self) -> None:
        turn = self._game.turn_color
        self._turn_label.setText(f"Turn: {turn.name}")

        state = self._game.game_state()
        if state == UiGameState.ONGOING:
            return
        if state == UiGameState.DRAW:
            self._set_status("Game over: Draw")
        elif state == UiGameState.WHITE_VICTORY:
            self._set_status("Game over: White victory")
        elif state == UiGameState.BLACK_VICTORY:
            self._set_status("Game over: Black victory")

    def _set_status(self, text: str) -> None:
        self._status_label.setText(text)
