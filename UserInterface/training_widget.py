"""Training widget with real-time loss graphs."""

from __future__ import annotations

import os
import json
import time
import threading
from typing import Optional, Dict, Any, List

from PySide6 import QtCore, QtWidgets

# Try to import matplotlib for plotting
try:
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


class TrainingWorker(QtCore.QObject):
    """Worker that runs training in a separate thread."""
    
    # Signals for communicating with the main thread
    iteration_completed = QtCore.Signal(int, dict)  # iteration, metrics
    training_finished = QtCore.Signal()
    training_error = QtCore.Signal(str)
    log_message = QtCore.Signal(str)
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self._config = config
        self._should_stop = False
        self._trainer = None
    
    def run(self):
        """Run training loop."""
        try:
            from AI.config import TrainingConfig
            from AI.trainer import BetaZeroTrainer
            
            # Create training config
            train_config = TrainingConfig()
            
            if self._config["continue_training"]:
                # For continuing, we'll load from checkpoint
                train_config.device = self._config["device"]
            else:
                # New model configuration
                train_config.num_channels = self._config["num_channels"]
                train_config.num_res_blocks = self._config["num_res_blocks"]
                train_config.device = self._config["device"]
            
            # Training parameters
            train_config.games_per_iteration = self._config["games_per_iteration"]
            train_config.num_simulations = self._config["num_simulations"]
            train_config.batch_size = self._config["batch_size"]
            train_config.learning_rate = self._config["learning_rate"]
            
            self.log_message.emit(f"Creating trainer with device: {train_config.device}")
            
            # Create trainer
            self._trainer = BetaZeroTrainer(train_config)
            
            if self._config["continue_training"]:
                checkpoint_path = self._config["checkpoint_path"]
                self.log_message.emit(f"Loading checkpoint: {checkpoint_path}")
                self._trainer.load_model(checkpoint_path)
                self.log_message.emit(
                    f"Loaded replay buffer size: {len(self._trainer.replay_buffer)}/{train_config.buffer_size}"
                )
            
            self.log_message.emit("Starting training...")
            
            # Run training iterations
            num_iterations = self._config["iterations"]
            start_iter = self._trainer.iteration
            
            for i in range(start_iter, start_iter + num_iterations):
                if self._should_stop:
                    self.log_message.emit("Training stopped by user")
                    break
                
                self._trainer.iteration = i
                iter_start = time.time()
                
                self.log_message.emit(f"\n=== Iteration {i} ===")
                
                # Phase 1: Self-play
                self.log_message.emit("Phase 1: Self-play...")
                self._trainer.model.eval()
                # Reset per-batch outcome stats so the iteration report is accurate
                try:
                    self._trainer.self_play.reset_outcome_stats()
                except Exception:
                    # Older SelfPlayManager versions won't have outcome stats
                    pass

                examples = self._trainer.self_play.play_games(train_config.games_per_iteration)
                self._trainer.replay_buffer.add_batch(examples)
                
                games_this_iter = train_config.games_per_iteration
                self._trainer.total_games += games_this_iter
                self._trainer.total_examples += len(examples)
                
                self.log_message.emit(f"  Generated {len(examples)} examples from {games_this_iter} games")

                # Report per-iteration game outcomes (white/black/draw + draw reasons)
                try:
                    outcome_stats = self._trainer.self_play.get_outcome_stats()
                    white_wins = outcome_stats.get("white_wins", 0)
                    black_wins = outcome_stats.get("black_wins", 0)
                    draws = outcome_stats.get("draws", 0)
                    self.log_message.emit(
                        f"  Results: White {white_wins}, Black {black_wins}, Draw {draws}"
                    )

                    draw_reasons = outcome_stats.get("draw_reasons", {}) or {}
                    if draws and isinstance(draw_reasons, dict) and draw_reasons:
                        # Deterministic ordering for stable logs
                        parts = [f"{k}: {draw_reasons[k]}" for k in sorted(draw_reasons.keys())]
                        self.log_message.emit("  Draw reasons: " + ", ".join(parts))
                except Exception:
                    pass

                self.log_message.emit(f"  Buffer size: {len(self._trainer.replay_buffer)}/{train_config.buffer_size}")
                
                # Phase 2: Training
                metrics = {}
                if self._trainer.replay_buffer.is_ready(train_config.min_buffer_size):
                    self.log_message.emit("Phase 2: Training...")
                    self._trainer.model.train()
                    
                    num_batches = max(1, len(examples) // train_config.batch_size)
                    metrics = self._trainer._train_epoch(num_batches)
                    
                    self.log_message.emit(f"  Policy loss: {metrics['policy_loss']:.4f}")
                    self.log_message.emit(f"  Value loss: {metrics['value_loss']:.4f}")
                    self.log_message.emit(f"  Total loss: {metrics['total_loss']:.4f}")
                    
                    self._trainer.self_play.update_model(self._trainer.model)
                    self._trainer.scheduler.step()
                    self._trainer._log_metrics(metrics, games_this_iter, len(examples))
                else:
                    self.log_message.emit(f"Phase 2: Skipped (need {train_config.min_buffer_size} examples)")

                # Attach outcome stats to emitted metrics (safe for consumers that ignore them)
                try:
                    metrics = dict(metrics) if metrics else {}
                    metrics["game_results"] = self._trainer.self_play.get_outcome_stats()
                except Exception:
                    pass
                
                # Checkpointing
                if (i + 1) % train_config.checkpoint_interval == 0:
                    self._trainer._save_checkpoint()
                    self.log_message.emit(f"Saved checkpoint at iteration {i}")
                
                iter_time = time.time() - iter_start
                self.log_message.emit(f"Iteration time: {iter_time:.1f}s")
                
                # Emit metrics
                self.iteration_completed.emit(i, metrics)
            
            # Final checkpoint
            self._trainer._save_checkpoint()
            self.log_message.emit("\nTraining complete!")
            self.training_finished.emit()
            
        except Exception as e:
            import traceback
            error_msg = f"Training error: {str(e)}\n{traceback.format_exc()}"
            self.training_error.emit(error_msg)
    
    def stop(self):
        """Request training to stop."""
        self._should_stop = True


class LossPlotWidget(QtWidgets.QWidget):
    """Widget that displays real-time loss plots."""
    
    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        
        self._iterations: List[int] = []
        self._policy_losses: List[float] = []
        self._value_losses: List[float] = []
        self._total_losses: List[float] = []
        
        layout = QtWidgets.QVBoxLayout(self)
        
        if HAS_MATPLOTLIB:
            self._figure = Figure(figsize=(8, 6), dpi=100)
            self._canvas = FigureCanvas(self._figure)
            layout.addWidget(self._canvas)
            
            # Create subplots
            self._ax1 = self._figure.add_subplot(3, 1, 1)
            self._ax2 = self._figure.add_subplot(3, 1, 2)
            self._ax3 = self._figure.add_subplot(3, 1, 3)
            
            self._figure.tight_layout()
            self._init_plots()
        else:
            # Fallback: text-based display
            self._text_display = QtWidgets.QTextEdit(self)
            self._text_display.setReadOnly(True)
            self._text_display.setPlaceholderText(
                "Install matplotlib for graphical loss display.\n"
                "pip install matplotlib"
            )
            layout.addWidget(self._text_display)
    
    def _init_plots(self):
        """Initialize empty plots."""
        if not HAS_MATPLOTLIB:
            return
        
        for ax, title, color in [
            (self._ax1, "Policy Loss", "blue"),
            (self._ax2, "Value Loss", "green"),
            (self._ax3, "Total Loss", "red"),
        ]:
            ax.set_title(title)
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Loss")
            ax.grid(True, alpha=0.3)
        
        self._figure.tight_layout()
        self._canvas.draw()
    
    def update_data(self, iteration: int, metrics: Dict[str, float]):
        """Update plots with new data."""
        if not metrics:
            return
        
        self._iterations.append(iteration)
        self._policy_losses.append(metrics.get("policy_loss", 0))
        self._value_losses.append(metrics.get("value_loss", 0))
        self._total_losses.append(metrics.get("total_loss", 0))
        
        if HAS_MATPLOTLIB:
            self._update_plots()
        else:
            self._update_text()
    
    def _update_plots(self):
        """Redraw matplotlib plots."""
        for ax in [self._ax1, self._ax2, self._ax3]:
            ax.clear()
        
        # Policy loss
        self._ax1.plot(self._iterations, self._policy_losses, "b-", linewidth=1.5)
        self._ax1.set_title("Policy Loss")
        self._ax1.set_xlabel("Iteration")
        self._ax1.set_ylabel("Loss")
        self._ax1.grid(True, alpha=0.3)
        
        # Value loss
        self._ax2.plot(self._iterations, self._value_losses, "g-", linewidth=1.5)
        self._ax2.set_title("Value Loss")
        self._ax2.set_xlabel("Iteration")
        self._ax2.set_ylabel("Loss")
        self._ax2.grid(True, alpha=0.3)
        
        # Total loss
        self._ax3.plot(self._iterations, self._total_losses, "r-", linewidth=1.5)
        self._ax3.set_title("Total Loss")
        self._ax3.set_xlabel("Iteration")
        self._ax3.set_ylabel("Loss")
        self._ax3.grid(True, alpha=0.3)
        
        self._figure.tight_layout()
        self._canvas.draw()
    
    def _update_text(self):
        """Update text display (fallback without matplotlib)."""
        if not self._iterations:
            return
        
        text = "Loss History:\n\n"
        text += f"{'Iter':>6} | {'Policy':>10} | {'Value':>10} | {'Total':>10}\n"
        text += "-" * 45 + "\n"
        
        # Show last 20 entries
        start_idx = max(0, len(self._iterations) - 20)
        for i in range(start_idx, len(self._iterations)):
            text += f"{self._iterations[i]:>6} | {self._policy_losses[i]:>10.4f} | "
            text += f"{self._value_losses[i]:>10.4f} | {self._total_losses[i]:>10.4f}\n"
        
        self._text_display.setPlainText(text)
    
    def load_history(self, history_path: str):
        """Load and display existing training history."""
        if not os.path.exists(history_path):
            return
        
        try:
            with open(history_path, 'r') as f:
                history = json.load(f)
            
            self._iterations = history.get("iteration", [])
            self._policy_losses = history.get("policy_loss", [])
            self._value_losses = history.get("value_loss", [])
            self._total_losses = history.get("total_loss", [])
            
            if HAS_MATPLOTLIB:
                self._update_plots()
            else:
                self._update_text()
        except Exception as e:
            print(f"Failed to load history: {e}")
    
    def clear(self):
        """Clear all data."""
        self._iterations.clear()
        self._policy_losses.clear()
        self._value_losses.clear()
        self._total_losses.clear()
        
        if HAS_MATPLOTLIB:
            self._init_plots()
        else:
            self._text_display.clear()


class TrainingWidget(QtWidgets.QWidget):
    """Main training interface widget."""
    
    training_stopped = QtCore.Signal()
    
    def __init__(self, config: Dict[str, Any], parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        
        self._config = config
        self._worker: Optional[TrainingWorker] = None
        self._thread: Optional[QtCore.QThread] = None
        
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        
        # Header with status and controls
        header = QtWidgets.QHBoxLayout()
        
        self._status_label = QtWidgets.QLabel("Ready to start training")
        header.addWidget(self._status_label)
        
        header.addStretch()
        
        self._start_btn = QtWidgets.QPushButton("Start Training")
        self._start_btn.clicked.connect(self._start_training)
        header.addWidget(self._start_btn)
        
        self._stop_btn = QtWidgets.QPushButton("Stop Training")
        self._stop_btn.clicked.connect(self._stop_training)
        self._stop_btn.setEnabled(False)
        header.addWidget(self._stop_btn)
        
        self._close_btn = QtWidgets.QPushButton("Close")
        self._close_btn.clicked.connect(self._on_close)
        header.addWidget(self._close_btn)
        
        layout.addLayout(header)
        
        # Main content: splitter with plots and log
        splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical, self)
        
        # Loss plots
        self._plot_widget = LossPlotWidget(self)
        splitter.addWidget(self._plot_widget)
        
        # Load existing history if continuing
        if self._config.get("continue_training"):
            self._plot_widget.load_history("AI/logs/history.json")
        
        # Log output
        log_group = QtWidgets.QGroupBox("Training Log")
        log_layout = QtWidgets.QVBoxLayout(log_group)
        
        self._log_text = QtWidgets.QTextEdit(self)
        self._log_text.setReadOnly(True)
        self._log_text.setMaximumHeight(200)
        log_layout.addWidget(self._log_text)
        
        splitter.addWidget(log_group)
        
        # Set splitter sizes
        splitter.setSizes([400, 200])
        
        layout.addWidget(splitter)
        
        # Progress bar
        self._progress = QtWidgets.QProgressBar(self)
        self._progress.setRange(0, self._config.get("iterations", 100))
        self._progress.setValue(0)
        layout.addWidget(self._progress)
        
        # Config summary
        config_text = self._format_config()
        self._log_text.append(config_text)
    
    def _format_config(self) -> str:
        """Format config as readable text."""
        lines = ["Training Configuration:"]
        lines.append("-" * 40)
        
        if self._config.get("continue_training"):
            lines.append(f"Mode: Continue training")
            lines.append(f"Checkpoint: {self._config.get('checkpoint_path', 'N/A')}")
        else:
            lines.append(f"Mode: New model")
            lines.append(f"Channels: {self._config.get('num_channels', 64)}")
            lines.append(f"Residual blocks: {self._config.get('num_res_blocks', 6)}")
        
        lines.append(f"Iterations: {self._config.get('iterations', 100)}")
        lines.append(f"Games/iteration: {self._config.get('games_per_iteration', 100)}")
        lines.append(f"MCTS simulations: {self._config.get('num_simulations', 80)}")
        lines.append(f"Batch size: {self._config.get('batch_size', 256)}")
        lines.append(f"Learning rate: {self._config.get('learning_rate', 0.001)}")
        lines.append(f"Device: {self._config.get('device', 'auto')}")
        lines.append("-" * 40)
        
        return "\n".join(lines)
    
    def _start_training(self):
        """Start training in background thread."""
        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._status_label.setText("Training in progress...")
        
        # Create worker and thread
        self._thread = QtCore.QThread()
        self._worker = TrainingWorker(self._config)
        self._worker.moveToThread(self._thread)
        
        # Connect signals
        self._thread.started.connect(self._worker.run)
        self._worker.iteration_completed.connect(self._on_iteration_completed)
        self._worker.log_message.connect(self._on_log_message)
        self._worker.training_finished.connect(self._on_training_finished)
        self._worker.training_error.connect(self._on_training_error)
        
        # Start
        self._thread.start()
    
    def _stop_training(self):
        """Request training to stop."""
        if self._worker:
            self._worker.stop()
        self._stop_btn.setEnabled(False)
        self._status_label.setText("Stopping training...")
    
    def _on_iteration_completed(self, iteration: int, metrics: dict):
        """Handle iteration completion."""
        self._progress.setValue(iteration + 1)
        self._plot_widget.update_data(iteration, metrics)
    
    def _on_log_message(self, message: str):
        """Handle log message."""
        self._log_text.append(message)
        # Auto-scroll to bottom
        scrollbar = self._log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
    
    def _on_training_finished(self):
        """Handle training completion."""
        self._cleanup_thread()
        self._status_label.setText("Training completed!")
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
    
    def _on_training_error(self, error: str):
        """Handle training error."""
        self._cleanup_thread()
        self._log_text.append(f"\nERROR: {error}")
        self._status_label.setText("Training failed!")
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        
        QtWidgets.QMessageBox.critical(
            self,
            "Training Error",
            f"Training failed with error:\n\n{error[:500]}"
        )
    
    def _cleanup_thread(self):
        """Clean up worker thread."""
        if self._thread:
            self._thread.quit()
            self._thread.wait()
            self._thread = None
            self._worker = None
    
    def _on_close(self):
        """Handle close button."""
        if self._thread and self._thread.isRunning():
            reply = QtWidgets.QMessageBox.question(
                self,
                "Training in Progress",
                "Training is still running. Stop and close?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No
            )
            if reply == QtWidgets.QMessageBox.No:
                return
            
            self._stop_training()
            # Give some time for cleanup
            if self._thread:
                self._thread.quit()
                self._thread.wait(5000)  # Wait up to 5 seconds
        
        self.training_stopped.emit()
    
    def closeEvent(self, event):
        """Handle widget close."""
        self._cleanup_thread()
        super().closeEvent(event)
