"""Main window for the chess UI with multiple game modes."""

from __future__ import annotations

from typing import Optional, Dict, Any

from PySide6 import QtCore, QtWidgets

from .board_widget import BoardWidget, ClickedSquare
from .engine_adapter import GameAdapter, Square, UiGameState
from .evaluation_bar import EvaluationBar
from .dialogs import (
    GameMode,
    ModeSelectionDialog,
    HumanVsAIConfigDialog,
    AIvsAIConfigDialog,
    TrainingConfigDialog,
)


class AIThinkingWorker(QtCore.QObject):
    """Worker that runs AI move computation in a background thread."""
    
    move_ready = QtCore.Signal(object, object)  # from_sq, to_sq
    error = QtCore.Signal(str)
    
    def __init__(self, ai_player, game_adapter):
        super().__init__()
        self._ai_player = ai_player
        self._game_adapter = game_adapter
    
    def run(self):
        """Compute best move."""
        try:
            from_sq, to_sq = self._ai_player.get_best_move(self._game_adapter)
            self.move_ready.emit(from_sq, to_sq)
        except Exception as e:
            self.error.emit(str(e))


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ML_sak — Chess")
        self.setMinimumSize(600, 700)
        
        # Game state
        self._game: Optional[GameAdapter] = None
        self._mode: GameMode = GameMode.HUMAN_VS_HUMAN
        self._mode_config: Dict[str, Any] = {}
        
        # AI players
        self._white_ai = None
        self._black_ai = None
        self._ai_thinking = False
        self._ai_thread: Optional[QtCore.QThread] = None
        
        # AI vs AI timer
        self._ai_timer = QtCore.QTimer(self)
        self._ai_timer.timeout.connect(self._trigger_ai_move)
        
        # UI components
        self._board: Optional[BoardWidget] = None
        self._training_widget = None
        self._eval_bar_left: Optional[EvaluationBar] = None
        self._eval_bar_right: Optional[EvaluationBar] = None
        
        self._setup_ui()
    
    def _setup_ui(self):
        """Set up the main UI layout."""
        root = QtWidgets.QWidget(self)
        self.setCentralWidget(root)
        
        self._main_layout = QtWidgets.QVBoxLayout(root)
        
        # Header with controls
        header = QtWidgets.QHBoxLayout()
        self._main_layout.addLayout(header)
        
        self._turn_label = QtWidgets.QLabel(self)
        header.addWidget(self._turn_label)
        
        header.addStretch(1)
        
        self._mode_btn = QtWidgets.QPushButton("Change Mode", self)
        self._mode_btn.clicked.connect(self._show_mode_selection)
        header.addWidget(self._mode_btn)
        
        self._new_game_btn = QtWidgets.QPushButton("New Game", self)
        self._new_game_btn.clicked.connect(self._on_new_game)
        header.addWidget(self._new_game_btn)
        
        self._undo_btn = QtWidgets.QPushButton("Undo", self)
        self._undo_btn.clicked.connect(self._on_undo)
        header.addWidget(self._undo_btn)
        
        # Game container (will hold either board or training widget)
        self._game_container = QtWidgets.QWidget(self)
        self._game_container_layout = QtWidgets.QVBoxLayout(self._game_container)
        self._game_container_layout.setContentsMargins(0, 0, 0, 0)
        self._main_layout.addWidget(self._game_container)
        
        # Status bar
        self._status_label = QtWidgets.QLabel(self)
        self._main_layout.addWidget(self._status_label)
        
        self._set_status("Select a game mode to begin.")
    
    def _show_mode_selection(self):
        """Show the mode selection dialog and handle nested config dialogs.

        Behavior:
        - On initial launch (no game/training yet):
          * Cancel/close on the mode dialog exits the application.
          * Cancel/close on a config dialog (e.g. Human vs AI settings)
            returns to the mode selection dialog.
        - When changing mode during a game/training session:
          * Cancel/close on the mode dialog simply returns to the
            current view without changing anything.
          * Cancel/close on a config dialog returns to the mode
            selection dialog, allowing another choice or cancel.
        """
        # Stop any AI thinking
        self._stop_ai()

        # Detect if this was invoked from an already running game/training
        # with a visible main window (via the "Change Mode" button).
        from_running = self.isVisible() and (
            self._game is not None or self._training_widget is not None
        )

        # In that case, hide the current main window while the mode
        # selection dialog is shown so the old board isn't visible in
        # parallel with the menu.
        if from_running:
            self.hide()

        while True:
            dialog = ModeSelectionDialog(self)
            if dialog.exec() != QtWidgets.QDialog.Accepted:
                # Cancel/close on the mode dialog should always close
                # the main window and terminate the application,
                # regardless of whether this was the initial launch
                # or invoked via the "Change Mode" button.
                self.close()
                app = QtWidgets.QApplication.instance()
                if app is not None:
                    app.quit()
                return

            mode = dialog.selected_mode
            if mode is None:
                # No mode chosen, re-show the mode selection.
                continue

            self._mode = mode

            # Human vs Human has no extra configuration
            if mode == GameMode.HUMAN_VS_HUMAN:
                self._mode_config = {}
                self._start_game_mode()
                if from_running:
                    self.show()
                return

            # Modes with additional configuration dialogs. If the user
            # cancels those dialogs, go back to the mode selection loop.
            if mode == GameMode.HUMAN_VS_AI:
                config_dialog = HumanVsAIConfigDialog(self)
                if config_dialog.exec() == QtWidgets.QDialog.Accepted:
                    self._mode_config = config_dialog.config
                    self._start_game_mode()
                    if from_running:
                        self.show()
                    return
                # else: back to mode selection
                continue

            if mode == GameMode.AI_VS_AI:
                config_dialog = AIvsAIConfigDialog(self)
                if config_dialog.exec() == QtWidgets.QDialog.Accepted:
                    self._mode_config = config_dialog.config
                    self._start_game_mode()
                    if from_running:
                        self.show()
                    return
                continue

            if mode == GameMode.TRAINING:
                config_dialog = TrainingConfigDialog(self)
                if config_dialog.exec() == QtWidgets.QDialog.Accepted:
                    self._mode_config = config_dialog.config
                    self._start_training_mode()
                    if from_running:
                        self.show()
                    return
                continue
    
    def _start_game_mode(self):
        """Start a new game with the selected mode."""
        # Clear existing widgets
        self._clear_game_container()
        
        # Update window title
        self.setWindowTitle(f"ML_sak — {self._mode.value}")
        
        # Create game
        self._game = GameAdapter(default_rules=True)
        
        # Initialize AI players if needed (before creating bars)
        self._init_ai_players()
        
        # Determine if we need evaluation bars and which ones
        needs_eval = self._mode in [GameMode.HUMAN_VS_AI, GameMode.AI_VS_AI]
        two_models = (self._mode == GameMode.AI_VS_AI and 
                     self._white_ai is not None and 
                     self._black_ai is not None and
                     self._mode_config.get("white_model_path") != self._mode_config.get("black_model_path"))
        
        # Create horizontal layout for board and eval bars
        board_layout = QtWidgets.QHBoxLayout()
        
        if needs_eval:
            if two_models:
                # Two different models: bars on both sides
                self._eval_bar_left = EvaluationBar("White Model", self)
                self._eval_bar_right = EvaluationBar("Black Model", self)
                board_layout.addWidget(self._eval_bar_left)
            else:
                # One model or Human vs AI: bar on left only
                self._eval_bar_left = EvaluationBar("", self)
                board_layout.addWidget(self._eval_bar_left)
        
        # Create board widget
        self._board = BoardWidget(self._game, self)
        self._board.squareClicked.connect(self._on_square_clicked)
        board_layout.addWidget(self._board, alignment=QtCore.Qt.AlignCenter)
        
        if needs_eval and two_models:
            board_layout.addWidget(self._eval_bar_right)
        
        self._game_container_layout.addLayout(board_layout)
        
        # Update controls visibility
        self._new_game_btn.setVisible(True)
        self._undo_btn.setVisible(True)
        self._turn_label.setVisible(True)
        
        self._set_status("Click a piece, then a destination square.")
        self._refresh_labels()
        
        # Initial evaluation update
        self._update_evaluation()
        
        # Start AI if it's AI's turn
        self._check_ai_turn()
    
    def _start_training_mode(self):
        """Start the training interface."""
        from .training_widget import TrainingWidget
        
        # Clear existing widgets
        self._clear_game_container()
        
        # Update window title
        self.setWindowTitle("ML_sak — Training")
        
        # Hide game controls
        self._new_game_btn.setVisible(False)
        self._undo_btn.setVisible(False)
        self._turn_label.setVisible(False)
        self._status_label.setVisible(False)
        
        # Create training widget
        self._training_widget = TrainingWidget(self._mode_config, self)
        self._training_widget.training_stopped.connect(self._on_training_stopped)
        self._game_container_layout.addWidget(self._training_widget)
    
    def _on_training_stopped(self):
        """Handle training stopped."""
        self._status_label.setVisible(True)
        self._set_status("Training stopped.")
        self._show_mode_selection()
    
    def _clear_game_container(self):
        """Clear the game container widget."""
        # Stop AI
        self._stop_ai()
        
        # Clear training widget
        if self._training_widget:
            self._training_widget.setParent(None)
            self._training_widget.deleteLater()
            self._training_widget = None
        
        # Clear board
        if self._board:
            self._board.setParent(None)
            self._board.deleteLater()
            self._board = None
        
        # Clear evaluation bars
        if self._eval_bar_left:
            self._eval_bar_left.setParent(None)
            self._eval_bar_left.deleteLater()
            self._eval_bar_left = None
        if self._eval_bar_right:
            self._eval_bar_right.setParent(None)
            self._eval_bar_right.deleteLater()
            self._eval_bar_right = None
        
        # Clear AI players
        self._white_ai = None
        self._black_ai = None
    
    def _init_ai_players(self):
        """Initialize AI players based on mode."""
        from .ai_adapter import AIPlayer
        
        self._white_ai = None
        self._black_ai = None
        
        if self._mode == GameMode.HUMAN_VS_AI:
            human_color = self._mode_config.get("human_color", "white")
            model_path = self._mode_config.get("model_path")
            sims = self._mode_config.get("num_simulations", 200)
            device = self._mode_config.get("device", "cpu")
            
            self._set_status("Loading AI model...")
            QtWidgets.QApplication.processEvents()
            
            try:
                ai = AIPlayer(model_path=model_path, num_simulations=sims, device=device)
                
                if human_color == "white":
                    self._black_ai = ai
                else:
                    self._white_ai = ai
                
                self._set_status("AI loaded. Click a piece to move.")
            except Exception as e:
                self._set_status(f"Failed to load AI: {e}")
                QtWidgets.QMessageBox.warning(
                    self,
                    "AI Load Error",
                    f"Failed to load AI model:\n{e}"
                )
        
        elif self._mode == GameMode.AI_VS_AI:
            white_path = self._mode_config.get("white_model_path")
            white_sims = self._mode_config.get("white_simulations", 200)
            black_path = self._mode_config.get("black_model_path")
            black_sims = self._mode_config.get("black_simulations", 200)
            device = self._mode_config.get("device", "cpu")
            
            self._set_status("Loading AI models...")
            QtWidgets.QApplication.processEvents()
            
            try:
                self._white_ai = AIPlayer(model_path=white_path, num_simulations=white_sims, device=device)
                self._black_ai = AIPlayer(model_path=black_path, num_simulations=black_sims, device=device)
                self._set_status("AIs loaded. Watch them play!")
            except Exception as e:
                self._set_status(f"Failed to load AI: {e}")
                QtWidgets.QMessageBox.warning(
                    self,
                    "AI Load Error",
                    f"Failed to load AI models:\n{e}"
                )
    
    def _check_ai_turn(self):
        """Check if it's an AI's turn and trigger move if so."""
        if self._game is None or self._ai_thinking:
            return
        
        if self._game.game_state() != UiGameState.ONGOING:
            self._ai_timer.stop()
            return
        
        import GameEnginePython as ge
        turn = self._game.turn_color
        
        ai_player = None
        if turn == ge.Color.White and self._white_ai:
            ai_player = self._white_ai
        elif turn == ge.Color.Black and self._black_ai:
            ai_player = self._black_ai
        
        if ai_player:
            self._trigger_ai_move_async(ai_player)
    
    def _trigger_ai_move_async(self, ai_player):
        """Trigger AI move computation in background thread."""
        self._ai_thinking = True
        self._set_status("AI is thinking...")
        
        # Disable controls during thinking
        if self._board:
            self._board.setEnabled(False)
        
        # Create worker and thread
        self._ai_thread = QtCore.QThread()
        worker = AIThinkingWorker(ai_player, self._game)
        worker.moveToThread(self._ai_thread)
        
        # Connect signals
        self._ai_thread.started.connect(worker.run)
        worker.move_ready.connect(self._on_ai_move_ready)
        worker.error.connect(self._on_ai_error)
        
        # Clean up when done
        worker.move_ready.connect(self._ai_thread.quit)
        worker.error.connect(self._ai_thread.quit)
        
        # Store reference to prevent garbage collection
        self._ai_worker = worker
        
        self._ai_thread.start()
    
    def _on_ai_move_ready(self, from_sq: Square, to_sq: Square):
        """Handle AI move ready."""
        self._ai_thinking = False
        
        # Re-enable controls
        if self._board:
            self._board.setEnabled(True)
        
        # Play the move
        if self._game:
            try:
                self._game.play_move(from_sq, to_sq)
                
                if self._board:
                    self._board.refresh()
                
                self._refresh_labels()
                self._update_evaluation()
                
                # Check for next AI turn (AI vs AI mode)
                if self._mode == GameMode.AI_VS_AI:
                    delay = int(self._mode_config.get("move_delay", 0.5) * 1000)
                    self._ai_timer.start(delay)
                else:
                    self._check_ai_turn()
                    
            except Exception as e:
                self._set_status(f"AI move failed: {e}")
    
    def _on_ai_error(self, error: str):
        """Handle AI error."""
        self._ai_thinking = False
        
        if self._board:
            self._board.setEnabled(True)
        
        self._set_status(f"AI error: {error}")
    
    def _trigger_ai_move(self):
        """Trigger AI move (called by timer for AI vs AI)."""
        self._ai_timer.stop()
        self._check_ai_turn()
    
    def _stop_ai(self):
        """Stop AI computation."""
        self._ai_timer.stop()
        self._ai_thinking = False
        
        if self._ai_thread and self._ai_thread.isRunning():
            self._ai_thread.quit()
            self._ai_thread.wait(1000)
            self._ai_thread = None
    
    def _on_new_game(self) -> None:
        """Start a new game with current settings."""
        self._stop_ai()
        self._start_game_mode()
    
    def _on_square_clicked(self, clicked: ClickedSquare) -> None:
        """Handle square click during game."""
        if self._game is None or self._board is None:
            return
        
        if self._game.game_state() != UiGameState.ONGOING:
            return
        
        # Don't allow clicks during AI thinking
        if self._ai_thinking:
            return
        
        # In AI vs AI mode, human can't move
        if self._mode == GameMode.AI_VS_AI:
            return
        
        # Check if it's human's turn
        import GameEnginePython as ge
        turn = self._game.turn_color
        
        if turn == ge.Color.White and self._white_ai:
            self._set_status("Wait for AI to move.")
            return
        if turn == ge.Color.Black and self._black_ai:
            self._set_status("Wait for AI to move.")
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
            except Exception as ex:
                self._set_status(f"Move failed: {ex}")
                return
            
            self._board.set_selected(None)
            self._board.clear_legal_destinations()
            self._board.refresh()
            self._refresh_labels()
            self._update_evaluation()
            
            # Check if AI should move next
            self._check_ai_turn()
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
        """Undo last move."""
        if self._game is None or self._board is None:
            return
        
        # Stop AI if thinking
        self._stop_ai()
        
        try:
            self._game.undo_last_move()
            
            # In Human vs AI, undo twice to get back to human's turn
            if self._mode == GameMode.HUMAN_VS_AI:
                try:
                    self._game.undo_last_move()
                except:
                    pass  # Ignore if can't undo again
                    
        except Exception as ex:
            self._set_status(f"Undo failed: {ex}")
            return
        
        self._board.set_selected(None)
        self._board.clear_legal_destinations()
        self._board.refresh()
        self._refresh_labels()
        self._update_evaluation()
        self._set_status("Undid last move.")
    
    def _set_selection(self, square: Square | None) -> None:
        """Set the selected square."""
        if self._board is None or self._game is None:
            return
        
        self._board.set_selected(square)
        if square is None:
            self._board.clear_legal_destinations()
            return
        
        self._board.set_legal_destinations(self._game.legal_destinations(square))
    
    def _update_evaluation(self) -> None:
        """Update evaluation bars if present."""
        if self._game is None:
            return
        
        # Only update if game is ongoing
        if self._game.game_state() != UiGameState.ONGOING:
            return
        
        # Update left bar (White model in AI vs AI, or single model)
        if self._eval_bar_left is not None:
            try:
                if self._white_ai is not None:
                    eval_value = self._white_ai.evaluate_position(self._game)
                elif self._black_ai is not None:
                    eval_value = self._black_ai.evaluate_position(self._game)
                else:
                    return
                
                self._eval_bar_left.set_evaluation(eval_value)
            except Exception as e:
                print(f"Failed to update left evaluation: {e}")
        
        # Update right bar (Black model in AI vs AI with different models)
        if self._eval_bar_right is not None and self._black_ai is not None:
            try:
                eval_value = self._black_ai.evaluate_position(self._game)
                self._eval_bar_right.set_evaluation(eval_value)
            except Exception as e:
                print(f"Failed to update right evaluation: {e}")
    
    def _refresh_labels(self) -> None:
        """Refresh turn and status labels."""
        if self._game is None:
            return
        
        turn = self._game.turn_color
        turn_name = turn.name
        
        # Add indicator for who controls this color
        if self._mode == GameMode.HUMAN_VS_AI:
            human_color = self._mode_config.get("human_color", "white")
            if (turn_name.lower() == human_color):
                turn_name += " (Human)"
            else:
                turn_name += " (AI)"
        elif self._mode == GameMode.AI_VS_AI:
            turn_name += " (AI)"
        
        self._turn_label.setText(f"Turn: {turn_name}")
        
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
        """Set the status label text."""
        self._status_label.setText(text)
    
    def closeEvent(self, event):
        """Handle window close."""
        self._stop_ai()
        
        if self._training_widget:
            self._training_widget.close()
        
        super().closeEvent(event)
