#pragma once

#include <cstdint>
#include <functional>
#include <vector>

// Forward declarations
class Board;
struct CompactMove;

namespace mcts {

// Why a self-play game ended in a draw (when winner == 0).
// This is primarily used to shape training targets (e.g., discourage repetition draws).
enum class DrawReason : uint8_t {
    None = 0,
    ThreefoldRepetition = 1,
    FiftyMoveRule = 2,
    MaxMoves = 3,
    StalemateOrOther = 4,
};

// Result from neural network evaluation
struct EvalResult {
    float value;                    // V(s) in [-1, 1]
    std::vector<float> policy;      // P(s,a) for each legal move (same order as moves)
};

// Callback type for batched neural network evaluation
// Takes: boards and their legal moves
// Returns: value and policy for each position
using BatchEvalCallback = std::function<std::vector<EvalResult>(
    const std::vector<const Board*>& boards,
    const std::vector<std::vector<CompactMove>>& legalMoves
)>;

// Training example generated from self-play
struct TrainingExample {
    std::vector<float> boardPlanes;     // Encoded board state (13 * H * W floats: 10 piece planes + stm + repetition + halfmove)
    std::vector<float> policy;          // MCTS visit distribution over all moves
    float outcome;                      // Game result: +1 win, 0 draw, -1 loss
    int moveIndex;                      // Which move in the game
};

// Result of a complete self-play game
struct GameResult {
    std::vector<TrainingExample> examples;
    int8_t winner;      // +1 = white, -1 = black, 0 = draw
    DrawReason drawReason = DrawReason::None;
    int numMoves;
    uint64_t gameId;
};

// MCTS configuration
struct MCTSConfig {
    int numSimulations = 800;       // Number of MCTS simulations per move
    float cpuct = 1.5f;             // Exploration constant
    float dirichletAlpha = 0.3f;    // Dirichlet noise alpha
    float dirichletEps = 0.25f;     // Weight of Dirichlet noise at root
    float temperature = 1.0f;       // Temperature for move selection
    int tempDropMove = 30;          // Move number to drop temperature to ~0
    int batchSize = 32;             // Batch size for NN evaluation (increased from 8)
    bool addNoise = true;           // Whether to add Dirichlet noise at root
    
    // First Play Urgency: value to use for unvisited nodes
    // If fpuReduction > 0, unvisited Q = parentValue - fpuReduction
    // This encourages exploring moves the NN likes before random exploration
    float fpuReduction = 0.25f;     // Reduction from parent value for unvisited children
    bool useFpu = true;             // Whether to use FPU (false = use Q=0 for unvisited)
    
    // Draw detection settings
    int maxGameMoves = 500;         // Maximum moves before draw
    int fiftyMoveLimit = 100;       // Half-moves for 50-move rule (100 half-moves = 50 full moves)
};

} // namespace mcts
