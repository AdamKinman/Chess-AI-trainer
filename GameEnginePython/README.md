## Python bindings

This unified package provides Python bindings for both the GameEngine (core game/board functionality) and MCTS (Monte Carlo Tree Search for AlphaZero-style training).

### Installation

Build/install the Python extension from the repository root:

```bash
python -m pip install -e .\GameEnginePython\
```

### Usage

```python
import GameEnginePython as ge

# GameEngine functionality
game = ge.Game()
game.start()
game.expand()
moves = game.get_legal_moves()

# MCTS functionality
config = ge.MCTSConfig()
config.num_simulations = 100
worker = ge.SelfPlayWorker(config)
```

### Available symbols

**GameEngine:**
- `Game`, `Board`, `CompactMove`
- `Color`, `GameState`, `PieceType`, `PieceOnBoard`
- Board constants: `BOARD_WIDTH`, `BOARD_HEIGHT`, `BOARD_SIZE`
- Piece constants: `PIECE_NONE`, `PIECE_KING`, `PIECE_QUEEN`, `PIECE_ROOK`, `PIECE_BISHOP`, `PIECE_KNIGHT`, `PIECE_PAWN`, `PIECE_COLOR_BIT`
- Move flags: `FLAG_NONE`, `FLAG_CAPTURE`, `FLAG_PROMOTION`, `FLAG_CASTLING`, `FLAG_EN_PASSANT`, `FLAG_DOUBLE_PAWN`

**MCTS:**
- `MCTSConfig`, `MCTS`, `SelfPlayWorker`
- `MoveEncoder`, `TrainingExample`, `GameResult`, `EvalResult`
- Constants: `POLICY_SIZE`, `SIMPLE_POLICY_SIZE`
