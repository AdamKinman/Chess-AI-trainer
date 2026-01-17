"""Python package wrapper for the compiled GameEngine and MCTS bindings.

When running from the repository root, this package is imported from the local
source tree (this folder). The compiled extension module may, however, live in
the active environment's site-packages (e.g. after `pip install -e .\\GameEnginePython`).

This module loads the compiled extension from the local package if present; if
not, it falls back to the installed binary.

This package includes both:
- GameEngine: Core game/board functionality
- MCTS: Monte Carlo Tree Search for AI players
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
from pathlib import Path


def _ensure_native_loaded() -> None:
	try:
		from . import _GameEnginePython as _native  # noqa: F401
		return
	except ModuleNotFoundError:
		pass

	# Fall back to the installed extension module in site-packages.
	suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
	module_name = "GameEnginePython._GameEnginePython"

	for entry in (Path(p) for p in sys.path):
		pkg_dir = entry / "GameEnginePython"
		if not pkg_dir.is_dir():
			continue
		for candidate in pkg_dir.iterdir():
			name = candidate.name
			if name.startswith("_GameEnginePython") and name.endswith(suffixes):
				spec = importlib.util.spec_from_file_location(module_name, candidate)
				if spec is None or spec.loader is None:
					continue
				module = importlib.util.module_from_spec(spec)
				sys.modules[module_name] = module
				spec.loader.exec_module(module)
				return

	raise ModuleNotFoundError(
		"Could not find the compiled extension module '_GameEnginePython'. "
		"Rebuild with `python -m pip install -e .\\GameEnginePython\\ --no-cache-dir -v` "
		"and ensure you are running in the same Python environment."
	)


_ensure_native_loaded()

from ._GameEnginePython import *  # noqa: F401,F403,E402

# Explicitly list MCTS-related exports for documentation
__all__ = [
	# GameEngine exports
	"Color",
	"GameState",
	"PieceType",
	"PieceOnBoard",
	"Vector2d",
	"BOARD_WIDTH",
	"BOARD_HEIGHT",
	"BOARD_SIZE",
	"PIECE_NONE",
	"PIECE_KING",
	"PIECE_QUEEN",
	"PIECE_ROOK",
	"PIECE_BISHOP",
	"PIECE_KNIGHT",
	"PIECE_PAWN",
	"PIECE_COLOR_BIT",
	"CompactMove",
	"FLAG_NONE",
	"FLAG_CAPTURE",
	"FLAG_PROMOTION",
	"FLAG_CASTLING",
	"FLAG_EN_PASSANT",
	"FLAG_DOUBLE_PAWN",
	"Board",
	"Game",
	"boards_to_tensor_batch",
	# MCTS exports
	"DrawReason",
	"MCTSConfig",
	"MCTS",
	"SelfPlayWorker",
	"MoveEncoder",
	"TrainingExample",
	"GameResult",
	"EvalResult",
	"POLICY_SIZE",
	"SIMPLE_POLICY_SIZE",
]
