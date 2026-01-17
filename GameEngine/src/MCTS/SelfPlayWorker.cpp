#include "MCTS/SelfPlayWorker.h"
#include "MCTS/MoveEncoder.h"

#include <GameEngine/BoardConfig.h>

namespace mcts {

SelfPlayWorker::SelfPlayWorker(const MCTSConfig& config)
    : m_config(config)
    , m_mcts(std::make_unique<MCTS>(config))
    , m_rng(std::random_device{}())
{
}

void SelfPlayWorker::setEvalCallback(BatchEvalCallback callback) {
    m_mcts->setEvalCallback(std::move(callback));
}

std::vector<float> SelfPlayWorker::encodeBoardPlanes(const Board& board, Color sideToMove,
                                                      const std::vector<uint64_t>& positionHistory) const {
    // 13 planes (no knights in this variant):
    // - 10 piece planes: 5 piece types × 2 colors (king, queen, rook, bishop, pawn)
    // - 1 side-to-move plane: all 1s if White to move else 0s
    // - 1 repetition count plane: 0.0 (first occurrence), 0.5 (once before), 1.0 (twice+ before)
    // - 1 halfmove clock plane: normalized 0-1 (halfmoveClock / 100)
    constexpr int NUM_PLANES = 13;
    std::vector<float> planes(NUM_PLANES * BOARD_HEIGHT * BOARD_WIDTH, 0.0f);
    
    // Piece type mapping: original (0-5) to new (0-4), skipping knight (index 4)
    // Original: 0=king, 1=queen, 2=rook, 3=bishop, 4=knight, 5=pawn
    // New:      0=king, 1=queen, 2=rook, 3=bishop, 4=pawn
    constexpr int PIECE_TYPE_MAP[6] = {0, 1, 2, 3, -1, 4};  // -1 for knight
    
    const auto& squares = board.squares();
    
    for (int y = 0; y < BOARD_HEIGHT; ++y) {
        for (int x = 0; x < BOARD_WIDTH; ++x) {
            uint8_t piece = squares[toIndex(x, y)];
            if (piece != PIECE_NONE) {
                int originalType = (piece & PIECE_TYPE_MASK) - 1;  // 0-5
                int mappedType = PIECE_TYPE_MAP[originalType];
                if (mappedType < 0) continue;  // Skip knight pieces
                
                int color = (piece & PIECE_COLOR_BIT) ? 1 : 0;  // 0=white, 1=black
                int planeIdx = mappedType + color * 5;
                int pixelIdx = y * BOARD_WIDTH + x;
                planes[planeIdx * BOARD_HEIGHT * BOARD_WIDTH + pixelIdx] = 1.0f;
            }
        }
    }

    // Side-to-move plane (plane 10)
    const float stm = (sideToMove == Color::White) ? 1.0f : 0.0f;
    const int stmBase = 10 * BOARD_HEIGHT * BOARD_WIDTH;
    for (int i = 0; i < BOARD_HEIGHT * BOARD_WIDTH; ++i) {
        planes[stmBase + i] = stm;
    }
    
    // Repetition count plane (plane 11)
    // Count how many times current position has occurred before
    uint64_t currentHash = board.hash();
    int repetitions = 0;
    for (size_t i = 0; i + 1 < positionHistory.size(); ++i) {  // Exclude current position
        if (positionHistory[i] == currentHash) {
            repetitions++;
        }
    }
    // Encode: 0 = first time, 0.5 = seen once before, 1.0 = seen 2+ times before
    float repValue = (repetitions == 0) ? 0.0f : ((repetitions == 1) ? 0.5f : 1.0f);
    const int repBase = 11 * BOARD_HEIGHT * BOARD_WIDTH;
    for (int i = 0; i < BOARD_HEIGHT * BOARD_WIDTH; ++i) {
        planes[repBase + i] = repValue;
    }
    
    // Halfmove clock plane (plane 12) - normalized to [0, 1]
    float halfmoveNorm = std::min(static_cast<float>(board.halfmoveClock()) / 100.0f, 1.0f);
    const int hmcBase = 12 * BOARD_HEIGHT * BOARD_WIDTH;
    for (int i = 0; i < BOARD_HEIGHT * BOARD_WIDTH; ++i) {
        planes[hmcBase + i] = halfmoveNorm;
    }
    
    return planes;
}

GameResult SelfPlayWorker::playGame() {
    GameResult result;
    result.gameId = m_nextGameId.fetch_add(1, std::memory_order_relaxed);
    result.numMoves = 0;
    result.winner = 0;
    result.drawReason = DrawReason::None;
    
    // Initialize game
    Game game(true);  // Default starting position
    game.start();
    
    // Position history for repetition detection
    std::vector<uint64_t> positionHistory;
    positionHistory.reserve(m_config.maxGameMoves);
    positionHistory.push_back(game.getBoard().hash());
    
    // Play until terminal or max moves reached
    while (game.getGameState() == GameState::Ongoing && 
           result.numMoves < m_config.maxGameMoves) {
        // Check for draw by repetition (threefold)
        uint64_t currentHash = game.getBoard().hash();
        int repetitions = 0;
        for (size_t i = 0; i < positionHistory.size() - 1; ++i) {
            if (positionHistory[i] == currentHash) {
                repetitions++;
            }
        }
        if (repetitions >= 2) {  // 3 occurrences total = threefold repetition
            result.winner = 0;  // Draw
            result.drawReason = DrawReason::ThreefoldRepetition;
            break;
        }
        
        // Check for 50-move rule
        if (game.getBoard().halfmoveClock() >= m_config.fiftyMoveLimit) {
            result.winner = 0;  // Draw
            result.drawReason = DrawReason::FiftyMoveRule;
            break;
        }
        
        // Determine temperature based on move number
        // Keep some residual exploration later in the game to reduce repetitive/drawish play.
        constexpr float LATE_GAME_TEMP = 0.20f;
        float temp = (result.numMoves < m_config.tempDropMove) ? m_config.temperature : LATE_GAME_TEMP;
        
        // Run MCTS search with position history for repetition detection
        m_mcts->reset();
        m_mcts->setPositionHistory(positionHistory, game.getBoard().halfmoveClock());
        auto visitDist = m_mcts->search(game);
        
        if (visitDist.empty()) {
            // No legal moves - game should be terminal
            break;
        }
        
        // Store training example with position history for repetition/halfmove encoding
        TrainingExample example;
        example.boardPlanes = encodeBoardPlanes(game.getBoard(), game.getTurnColor(), positionHistory);
        example.policy = m_mcts->getFullPolicy();
        example.outcome = 0.0f;  // Will be filled in after game ends
        example.moveIndex = result.numMoves;
        result.examples.push_back(std::move(example));
        
        // Select and play move
        CompactMove move = m_mcts->selectMove(temp);
        game.playMove(move);
        result.numMoves++;
        
        // Add new position to history
        positionHistory.push_back(game.getBoard().hash());
        
        // Expand new position to check for game termination (checkmate/stalemate)
        game.expand();
    }
    
    // Determine winner (if not already set by draw detection above)
    if (result.winner == 0) {
        // If we hit the move cap while the game is still ongoing, this is a draw by max-moves.
        if (game.getGameState() == GameState::Ongoing && result.numMoves >= m_config.maxGameMoves) {
            result.drawReason = DrawReason::MaxMoves;
        }

        GameState finalState = game.getGameState();
        if (finalState == GameState::WhiteVictory) {
            result.winner = 1;
        } else if (finalState == GameState::BlackVictory) {
            result.winner = -1;
        } else {
            result.winner = 0;  // Draw (stalemate or other)
            if (result.drawReason == DrawReason::None) {
                result.drawReason = DrawReason::StalemateOrOther;
            }
        }
    }
    
    // Fill in outcomes for all examples
    // Each example gets outcome from the perspective of the player who was to move
    for (size_t i = 0; i < result.examples.size(); ++i) {
        // Move i was made by white if i is even, black if i is odd
        bool whiteTurn = (i % 2 == 0);
        float outcome = static_cast<float>(result.winner);
        if (!whiteTurn) {
            outcome = -outcome;  // From black's perspective
        }
        result.examples[i].outcome = outcome;
    }
    
    m_gamesPlayed.fetch_add(1, std::memory_order_relaxed);
    m_totalMoves.fetch_add(result.numMoves, std::memory_order_relaxed);
    
    return result;
}

std::vector<GameResult> SelfPlayWorker::playGames(int numGames) {
    std::vector<GameResult> results;
    results.reserve(numGames);
    
    for (int i = 0; i < numGames; ++i) {
        results.push_back(playGame());
    }
    
    return results;
}

} // namespace mcts
