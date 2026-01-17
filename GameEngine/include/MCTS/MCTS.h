#pragma once

#include <memory>
#include <random>
#include <vector>

#include <GameEngine/Board.h>
#include <GameEngine/CompactMove.h>
#include <GameEngine/Game.h>

#include "MCTSNode.h"
#include "MoveEncoder.h"
#include "NodePool.h"
#include "Types.h"

namespace mcts {

// Monte Carlo Tree Search implementation
// Uses batched neural network evaluation for efficiency
//
// Performance optimizations:
// - Pre-allocated scratch buffers to avoid per-simulation allocations
// - Batched neural network evaluation for GPU efficiency
// - Memory pool for MCTS nodes to reduce malloc overhead
// - Incremental make/unmake on a single Board (avoids per-simulation copies)
class MCTS {
public:
    explicit MCTS(const MCTSConfig& config);
    ~MCTS() = default;
    
    // Set the evaluation callback (must be set before search)
    void setEvalCallback(BatchEvalCallback callback) { m_evalCallback = std::move(callback); }
    
    // Set position history for repetition detection (call before search)
    // History should contain Zobrist hashes of all positions in the game so far
    void setPositionHistory(const std::vector<uint64_t>& history, uint8_t halfmoveClock = 0) {
        m_positionHistory = history;
        m_rootHalfmoveClock = halfmoveClock;
    }
    
    // Run MCTS search from given game state
    // Returns visit distribution over legal moves
    std::vector<float> search(const Game& game);
    
    // Run MCTS search from board position
    // Board should have correct side to move set
    std::vector<float> searchFromBoard(const Board& board);
    
    // Get the legal moves for the last search (in same order as visit distribution)
    const std::vector<CompactMove>& getLegalMoves() const { return m_legalMoves; }
    
    // Select a move based on visit distribution and temperature
    CompactMove selectMove(float temperature);
    
    // Get full policy vector (for training)
    std::vector<float> getFullPolicy() const;
    
    // Reset tree for new game
    void reset();
    
    // Statistics
    int getNumSimulations() const { return m_config.numSimulations; }
    size_t getTreeSize() const { return m_nodePool.size(); }
    
private:
    // Run one simulation (select -> expand -> evaluate -> backprop)
    void runSimulation();
    
    // Run batch of simulations (collects leaves, evaluates, backprops)
    void runBatchedSimulations(int count);
    
    // Selection phase - descend tree using UCB with incremental make/unmake
    // Uses scratchBoard with undo stack, returns leaf node
    // posHistory is updated with positions visited (for repetition detection)
    // halfmoveClock is updated for 50-move rule tracking
    MCTSNode* selectWithBoard(Board& scratchBoard, std::vector<UndoInfo>& undoStack,
                               std::vector<uint64_t>& posHistory, uint8_t& halfmoveClock);
    
    // Expansion phase - create child nodes with priors from NN
    void expand(MCTSNode* node, const Board& board, const std::vector<CompactMove>& moves, 
                const std::vector<float>& priors);
    
    // Backpropagation phase - update statistics up the tree
    void backpropagate(MCTSNode* node, float value);
    
    // Add Dirichlet noise to root priors
    void addDirichletNoise(MCTSNode* root);
    
    // Evaluate terminal node
    float evaluateTerminal(const Game& game) const;
    
    // Check if position is terminal and get result (from perspective of side to move)
    // result: +1 = side to move wins, -1 = side to move loses, 0 = draw
    bool isTerminalPosition(Board& board, int& result) const;
    
    // Check for draw by insufficient material
    bool isInsufficientMaterial(const Board& board) const;
    
    // Generate legal moves for a position (filters pseudo-legal using makeMove/undoMove)
    void generateLegalMoves(Board& board, std::vector<CompactMove>& moves) const;
    
    MCTSConfig m_config;
    BatchEvalCallback m_evalCallback;
    NodePool m_nodePool;
    MCTSNode* m_root{nullptr};
    
    // Cached state
    std::vector<CompactMove> m_legalMoves;
    std::vector<float> m_visitDist;
    std::unique_ptr<Game> m_rootGame;
    Board m_rootBoard;  // Store root board for incremental operations
    
    // Position history for repetition detection (Zobrist hashes)
    std::vector<uint64_t> m_positionHistory;  // Passed in from game history
    uint8_t m_rootHalfmoveClock{0};           // Half-move clock at root for 50-move rule
    
    // Random number generator
    std::mt19937 m_rng;
    
    // Pre-allocated scratch space for batched evaluation (avoids per-batch allocations)
    std::vector<MCTSNode*> m_leafNodes;
    std::vector<Board> m_leafBoards;        // Store boards at leaf positions
    std::vector<int> m_leafDepths;          // Depth of each leaf (for color determination)
    std::vector<const Board*> m_batchBoards;
    std::vector<std::vector<CompactMove>> m_batchMovesList;
    std::vector<float> m_dirichletNoise;
    
    // Pre-allocated undo stack for selection (avoids allocation per simulation)
    std::vector<UndoInfo> m_undoStack;
    std::vector<CompactMove> m_scratchMoves;  // For legal move generation
    std::vector<uint64_t> m_scratchHistory;   // Scratch space for position history during selection
};

} // namespace mcts
