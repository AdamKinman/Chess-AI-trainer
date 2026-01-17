#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include <GameEngine/Board.h>
#include <GameEngine/Game.h>

#include "MCTS.h"
#include "Types.h"

namespace mcts {

// Runs self-play games to generate training data
class SelfPlayWorker {
public:
    explicit SelfPlayWorker(const MCTSConfig& config);
    ~SelfPlayWorker() = default;
    
    // Set the neural network evaluation callback
    void setEvalCallback(BatchEvalCallback callback);
    
    // Play a single game, return training examples
    GameResult playGame();
    
    // Play multiple games
    std::vector<GameResult> playGames(int numGames);
    
    // Configuration access
    const MCTSConfig& config() const { return m_config; }
    MCTSConfig& config() { return m_config; }
    
    // Statistics
    uint64_t gamesPlayed() const { return m_gamesPlayed; }
    uint64_t totalMoves() const { return m_totalMoves; }
    
private:
    // Encode current board state to training format (13 planes)
    // Planes: 10 piece planes (no knights) + side-to-move + repetition count + halfmove clock
    std::vector<float> encodeBoardPlanes(const Board& board, Color sideToMove,
                                          const std::vector<uint64_t>& positionHistory) const;
    
    MCTSConfig m_config;
    std::unique_ptr<MCTS> m_mcts;
    std::mt19937 m_rng;
    
    // Statistics
    std::atomic<uint64_t> m_gamesPlayed{0};
    std::atomic<uint64_t> m_totalMoves{0};
    std::atomic<uint64_t> m_nextGameId{1};
};

} // namespace mcts
