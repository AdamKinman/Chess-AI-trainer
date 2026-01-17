"""Mode selection and configuration dialogs."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Optional, Dict, Any

from PySide6 import QtCore, QtWidgets

from .ai_adapter import get_available_checkpoints, get_default_checkpoint


class GameMode(Enum):
    """Available game modes."""
    HUMAN_VS_HUMAN = "Human vs Human"
    HUMAN_VS_AI = "Human vs AI"
    AI_VS_AI = "AI vs AI"
    TRAINING = "Training"


class ModeSelectionDialog(QtWidgets.QDialog):
    """Dialog for selecting game mode."""
    
    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Select Game Mode")
        self.setModal(True)
        self.setMinimumWidth(350)
        
        self._selected_mode: Optional[GameMode] = None
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        
        # Title
        title = QtWidgets.QLabel("Choose a game mode:")
        title.setStyleSheet("font-size: 14px; font-weight: bold;")
        layout.addWidget(title)
        
        layout.addSpacing(10)
        
        # Mode buttons
        for mode in GameMode:
            btn = QtWidgets.QPushButton(mode.value, self)
            btn.setMinimumHeight(40)
            btn.clicked.connect(lambda checked, m=mode: self._select_mode(m))
            layout.addWidget(btn)
        
        layout.addSpacing(10)
        
        # Cancel button
        cancel_btn = QtWidgets.QPushButton("Cancel", self)
        cancel_btn.clicked.connect(self.reject)
        layout.addWidget(cancel_btn)
    
    def _select_mode(self, mode: GameMode):
        self._selected_mode = mode
        self.accept()
    
    @property
    def selected_mode(self) -> Optional[GameMode]:
        return self._selected_mode


class HumanVsAIConfigDialog(QtWidgets.QDialog):
    """Dialog for configuring Human vs AI game."""
    
    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Human vs AI Configuration")
        self.setModal(True)
        self.setMinimumWidth(400)
        
        self._config: Dict[str, Any] = {}
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QtWidgets.QFormLayout(self)
        
        # Player color selection
        self._color_combo = QtWidgets.QComboBox(self)
        self._color_combo.addItems(["White (Human first)", "Black (AI first)"])
        layout.addRow("Play as:", self._color_combo)
        
        # Model checkpoint selection
        self._model_combo = QtWidgets.QComboBox(self)
        checkpoints = get_available_checkpoints()
        if checkpoints:
            for cp in checkpoints:
                name = Path(cp).name
                self._model_combo.addItem(name, cp)
            # Select latest by default
            default = get_default_checkpoint()
            if default:
                idx = self._model_combo.findData(default)
                if idx >= 0:
                    self._model_combo.setCurrentIndex(idx)
        else:
            self._model_combo.addItem("No checkpoints found", None)
            self._model_combo.setEnabled(False)
        layout.addRow("AI Model:", self._model_combo)
        
        # Browse button for custom checkpoint
        browse_layout = QtWidgets.QHBoxLayout()
        self._custom_path = QtWidgets.QLineEdit(self)
        self._custom_path.setPlaceholderText("Or browse for custom checkpoint...")
        browse_layout.addWidget(self._custom_path)
        
        browse_btn = QtWidgets.QPushButton("Browse...", self)
        browse_btn.clicked.connect(self._browse_checkpoint)
        browse_layout.addWidget(browse_btn)
        layout.addRow("Custom:", browse_layout)
        
        # MCTS simulations
        self._sims_spin = QtWidgets.QSpinBox(self)
        self._sims_spin.setRange(10, 1000)
        self._sims_spin.setValue(200)
        self._sims_spin.setSingleStep(10)
        layout.addRow("MCTS Simulations:", self._sims_spin)
        
        # Device selection
        self._device_combo = QtWidgets.QComboBox(self)
        self._device_combo.addItems(["cpu", "cuda"])
        layout.addRow("Device:", self._device_combo)
        
        # Buttons
        layout.addRow(QtWidgets.QWidget())  # Spacer
        
        btn_layout = QtWidgets.QHBoxLayout()
        
        ok_btn = QtWidgets.QPushButton("Start Game", self)
        ok_btn.clicked.connect(self._on_accept)
        btn_layout.addWidget(ok_btn)
        
        cancel_btn = QtWidgets.QPushButton("Cancel", self)
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)
        
        layout.addRow(btn_layout)
    
    def _browse_checkpoint(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Model Checkpoint",
            "AI/model_weights",
            "PyTorch Checkpoints (*.pt);;All Files (*.*)"
        )
        if path:
            self._custom_path.setText(path)
    
    def _on_accept(self):
        # Gather configuration
        self._config = {
            "human_color": "white" if self._color_combo.currentIndex() == 0 else "black",
            "model_path": self._custom_path.text() or self._model_combo.currentData(),
            "num_simulations": self._sims_spin.value(),
            "device": self._device_combo.currentText(),
        }
        
        if not self._config["model_path"]:
            QtWidgets.QMessageBox.warning(
                self,
                "No Model Selected",
                "Please select a model checkpoint or browse for one."
            )
            return
        
        self.accept()
    
    @property
    def config(self) -> Dict[str, Any]:
        return self._config


class AIvsAIConfigDialog(QtWidgets.QDialog):
    """Dialog for configuring AI vs AI game."""
    
    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("AI vs AI Configuration")
        self.setModal(True)
        self.setMinimumWidth(450)
        
        self._config: Dict[str, Any] = {}
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QtWidgets.QFormLayout(self)
        
        checkpoints = get_available_checkpoints()
        
        # White AI model
        layout.addRow(QtWidgets.QLabel("<b>White AI:</b>"))
        
        self._white_model_combo = QtWidgets.QComboBox(self)
        if checkpoints:
            for cp in checkpoints:
                name = Path(cp).name
                self._white_model_combo.addItem(name, cp)
        else:
            self._white_model_combo.addItem("No checkpoints found", None)
        layout.addRow("Model:", self._white_model_combo)
        
        white_browse_layout = QtWidgets.QHBoxLayout()
        self._white_custom_path = QtWidgets.QLineEdit(self)
        self._white_custom_path.setPlaceholderText("Custom checkpoint...")
        white_browse_layout.addWidget(self._white_custom_path)
        white_browse_btn = QtWidgets.QPushButton("Browse...", self)
        white_browse_btn.clicked.connect(lambda: self._browse_checkpoint("white"))
        white_browse_layout.addWidget(white_browse_btn)
        layout.addRow("Custom:", white_browse_layout)
        
        self._white_sims = QtWidgets.QSpinBox(self)
        self._white_sims.setRange(10, 1000)
        self._white_sims.setValue(200)
        layout.addRow("Simulations:", self._white_sims)
        
        # Separator
        layout.addRow(QtWidgets.QWidget())
        
        # Black AI model
        layout.addRow(QtWidgets.QLabel("<b>Black AI:</b>"))
        
        self._black_model_combo = QtWidgets.QComboBox(self)
        if checkpoints:
            for cp in checkpoints:
                name = Path(cp).name
                self._black_model_combo.addItem(name, cp)
        else:
            self._black_model_combo.addItem("No checkpoints found", None)
        layout.addRow("Model:", self._black_model_combo)
        
        black_browse_layout = QtWidgets.QHBoxLayout()
        self._black_custom_path = QtWidgets.QLineEdit(self)
        self._black_custom_path.setPlaceholderText("Custom checkpoint...")
        black_browse_layout.addWidget(self._black_custom_path)
        black_browse_btn = QtWidgets.QPushButton("Browse...", self)
        black_browse_btn.clicked.connect(lambda: self._browse_checkpoint("black"))
        black_browse_layout.addWidget(black_browse_btn)
        layout.addRow("Custom:", black_browse_layout)
        
        self._black_sims = QtWidgets.QSpinBox(self)
        self._black_sims.setRange(10, 1000)
        self._black_sims.setValue(200)
        layout.addRow("Simulations:", self._black_sims)
        
        # Separator
        layout.addRow(QtWidgets.QWidget())
        
        # Device and delay
        self._device_combo = QtWidgets.QComboBox(self)
        self._device_combo.addItems(["cpu", "cuda"])
        layout.addRow("Device:", self._device_combo)
        
        self._delay_spin = QtWidgets.QDoubleSpinBox(self)
        self._delay_spin.setRange(0.0, 5.0)
        self._delay_spin.setValue(0.5)
        self._delay_spin.setSingleStep(0.1)
        self._delay_spin.setSuffix(" seconds")
        layout.addRow("Move delay:", self._delay_spin)
        
        # Buttons
        layout.addRow(QtWidgets.QWidget())
        
        btn_layout = QtWidgets.QHBoxLayout()
        
        ok_btn = QtWidgets.QPushButton("Start Game", self)
        ok_btn.clicked.connect(self._on_accept)
        btn_layout.addWidget(ok_btn)
        
        cancel_btn = QtWidgets.QPushButton("Cancel", self)
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)
        
        layout.addRow(btn_layout)
    
    def _browse_checkpoint(self, color: str):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            f"Select {color.title()} AI Checkpoint",
            "AI/model_weights",
            "PyTorch Checkpoints (*.pt);;All Files (*.*)"
        )
        if path:
            if color == "white":
                self._white_custom_path.setText(path)
            else:
                self._black_custom_path.setText(path)
    
    def _on_accept(self):
        white_path = self._white_custom_path.text() or self._white_model_combo.currentData()
        black_path = self._black_custom_path.text() or self._black_model_combo.currentData()
        
        if not white_path or not black_path:
            QtWidgets.QMessageBox.warning(
                self,
                "No Model Selected",
                "Please select model checkpoints for both AIs."
            )
            return
        
        self._config = {
            "white_model_path": white_path,
            "white_simulations": self._white_sims.value(),
            "black_model_path": black_path,
            "black_simulations": self._black_sims.value(),
            "device": self._device_combo.currentText(),
            "move_delay": self._delay_spin.value(),
        }
        
        self.accept()
    
    @property
    def config(self) -> Dict[str, Any]:
        return self._config


class TrainingConfigDialog(QtWidgets.QDialog):
    """Dialog for configuring training parameters."""
    
    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Training Configuration")
        self.setModal(True)
        self.setMinimumWidth(500)
        
        self._config: Dict[str, Any] = {}
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        
        # Training mode selection
        mode_group = QtWidgets.QGroupBox("Training Mode")
        mode_layout = QtWidgets.QVBoxLayout(mode_group)
        
        self._new_model_radio = QtWidgets.QRadioButton("Train new model")
        self._new_model_radio.setChecked(True)
        self._new_model_radio.toggled.connect(self._on_mode_changed)
        mode_layout.addWidget(self._new_model_radio)
        
        self._continue_radio = QtWidgets.QRadioButton("Continue training existing model")
        self._continue_radio.toggled.connect(self._on_mode_changed)
        mode_layout.addWidget(self._continue_radio)
        
        # Checkpoint selection for continuing
        checkpoint_layout = QtWidgets.QHBoxLayout()
        self._checkpoint_combo = QtWidgets.QComboBox(self)
        checkpoints = get_available_checkpoints()
        if checkpoints:
            for cp in checkpoints:
                name = Path(cp).name
                self._checkpoint_combo.addItem(name, cp)
        else:
            self._checkpoint_combo.addItem("No checkpoints found", None)
        self._checkpoint_combo.setEnabled(False)
        checkpoint_layout.addWidget(self._checkpoint_combo)
        
        self._browse_checkpoint_btn = QtWidgets.QPushButton("Browse...")
        self._browse_checkpoint_btn.clicked.connect(self._browse_checkpoint)
        self._browse_checkpoint_btn.setEnabled(False)
        checkpoint_layout.addWidget(self._browse_checkpoint_btn)
        mode_layout.addLayout(checkpoint_layout)
        
        layout.addWidget(mode_group)
        
        # Network architecture (for new models)
        self._arch_group = QtWidgets.QGroupBox("Network Architecture")
        arch_layout = QtWidgets.QFormLayout(self._arch_group)
        
        self._preset_combo = QtWidgets.QComboBox(self)
        self._preset_combo.addItems(["Small", "Medium", "Large", "Custom"])
        self._preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        arch_layout.addRow("Preset:", self._preset_combo)
        
        self._channels_spin = QtWidgets.QSpinBox(self)
        self._channels_spin.setRange(16, 512)
        self._channels_spin.setValue(64)
        self._channels_spin.setSingleStep(16)
        arch_layout.addRow("Channels:", self._channels_spin)
        
        self._blocks_spin = QtWidgets.QSpinBox(self)
        self._blocks_spin.setRange(2, 40)
        self._blocks_spin.setValue(6)
        arch_layout.addRow("Residual Blocks:", self._blocks_spin)
        
        layout.addWidget(self._arch_group)
        
        # Training parameters
        train_group = QtWidgets.QGroupBox("Training Parameters")
        train_layout = QtWidgets.QFormLayout(train_group)
        
        self._iterations_spin = QtWidgets.QSpinBox(self)
        self._iterations_spin.setRange(1, 100000)
        self._iterations_spin.setValue(100)
        train_layout.addRow("Iterations:", self._iterations_spin)
        
        self._games_spin = QtWidgets.QSpinBox(self)
        self._games_spin.setRange(1, 1000)
        self._games_spin.setValue(100)
        train_layout.addRow("Games per iteration:", self._games_spin)
        
        self._sims_spin = QtWidgets.QSpinBox(self)
        self._sims_spin.setRange(10, 2000)
        self._sims_spin.setValue(80)
        train_layout.addRow("MCTS Simulations:", self._sims_spin)
        
        self._batch_spin = QtWidgets.QSpinBox(self)
        self._batch_spin.setRange(16, 1024)
        self._batch_spin.setValue(256)
        self._batch_spin.setSingleStep(16)
        train_layout.addRow("Batch Size:", self._batch_spin)
        
        self._lr_spin = QtWidgets.QDoubleSpinBox(self)
        self._lr_spin.setRange(0.00001, 0.1)
        self._lr_spin.setValue(0.001)
        self._lr_spin.setDecimals(5)
        self._lr_spin.setSingleStep(0.0001)
        train_layout.addRow("Learning Rate:", self._lr_spin)
        
        self._device_combo = QtWidgets.QComboBox(self)
        self._device_combo.addItems(["auto", "cpu", "cuda"])
        train_layout.addRow("Device:", self._device_combo)
        
        layout.addWidget(train_group)
        
        # Buttons
        btn_layout = QtWidgets.QHBoxLayout()
        
        ok_btn = QtWidgets.QPushButton("Start Training", self)
        ok_btn.clicked.connect(self._on_accept)
        btn_layout.addWidget(ok_btn)
        
        cancel_btn = QtWidgets.QPushButton("Cancel", self)
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)
        
        layout.addLayout(btn_layout)
        
        # Apply initial preset
        self._on_preset_changed(0)
    
    def _on_mode_changed(self, checked: bool):
        is_continue = self._continue_radio.isChecked()
        self._checkpoint_combo.setEnabled(is_continue)
        self._browse_checkpoint_btn.setEnabled(is_continue)
        self._arch_group.setEnabled(not is_continue)
    
    def _on_preset_changed(self, index: int):
        presets = {
            0: {"channels": 32, "blocks": 4, "sims": 40, "games": 50, "batch": 128},  # Small
            1: {"channels": 64, "blocks": 6, "sims": 80, "games": 100, "batch": 256},  # Medium
            2: {"channels": 128, "blocks": 10, "sims": 400, "games": 80, "batch": 512},  # Large
        }
        
        if index in presets:
            p = presets[index]
            self._channels_spin.setValue(p["channels"])
            self._blocks_spin.setValue(p["blocks"])
            self._sims_spin.setValue(p["sims"])
            self._games_spin.setValue(p["games"])
            self._batch_spin.setValue(p["batch"])
    
    def _browse_checkpoint(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Model Checkpoint",
            "AI/model_weights",
            "PyTorch Checkpoints (*.pt);;All Files (*.*)"
        )
        if path:
            # Add to combo and select
            name = Path(path).name
            self._checkpoint_combo.addItem(name, path)
            self._checkpoint_combo.setCurrentIndex(self._checkpoint_combo.count() - 1)
    
    def _on_accept(self):
        is_continue = self._continue_radio.isChecked()
        
        if is_continue:
            checkpoint = self._checkpoint_combo.currentData()
            if not checkpoint:
                QtWidgets.QMessageBox.warning(
                    self,
                    "No Checkpoint Selected",
                    "Please select a checkpoint to continue training from."
                )
                return
        
        self._config = {
            "continue_training": is_continue,
            "checkpoint_path": self._checkpoint_combo.currentData() if is_continue else None,
            "num_channels": self._channels_spin.value(),
            "num_res_blocks": self._blocks_spin.value(),
            "iterations": self._iterations_spin.value(),
            "games_per_iteration": self._games_spin.value(),
            "num_simulations": self._sims_spin.value(),
            "batch_size": self._batch_spin.value(),
            "learning_rate": self._lr_spin.value(),
            "device": self._device_combo.currentText(),
        }
        
        self.accept()
    
    @property
    def config(self) -> Dict[str, Any]:
        return self._config
