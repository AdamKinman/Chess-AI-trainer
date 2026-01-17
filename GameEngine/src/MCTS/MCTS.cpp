#include "MCTS/MCTS.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace mcts {

MCTS::MCTS(const MCTSConfig& config)
    : m_config(config)
    , m_nodePool(config.numSimulations * 2) // Pre-allocate enough nodes
    , m_rng(std::random_device{}())
{
    // Pre-allocate all scratch buffers to avoid per-search allocations
    const int batchSize = config.batchSize;
    m_leafNodes.reserve(batchSize);
    m_leafBoards.reserve(batchSize);
    m_leafDepths.reserve(batchSize);
    m_batchBoards.reserve(batchSize);
    m_batchMovesList.reserve(batchSize);
    m_dirichletNoise.reserve(64);  // Typical max number of legal moves
    m_legalMoves.reserve(64);
    m_visitDist.reserve(64);
    m_undoStack.reserve(128);      // Max depth for selection
    m_scratchMoves.reserve(64);    // Scratch space for move generation
    m_scratchHistory.reserve(256); // Scratch space for position history during selection
    m_positionHistory.reserve(256);// Position history for repetition detection
}

void MCTS::reset() {
    m_nodePool.reset();
    m_root = nullptr;
    m_legalMoves.clear();
    m_visitDist.clear();
    m_rootGame.reset();
    m_undoStack.clear();
    m_positionHistory.clear();
    m_rootHalfmoveClock = 0;
}

std::vector<float> MCTS::search(const Game& game) {
    // Get position history from game for repetition detection
    m_positionHistory.clear();
    m_positionHistory.push_back(game.getBoard().hash());
    m_rootHalfmoveClock = game.getBoard().halfmoveClock();
    
    return searchFromBoard(game.getBoard());
}

std::vector<float> MCTS::searchFromBoard(const Board& board) {
    if (!m_evalCallback) {
        throw std::runtime_error("MCTS: evaluation callback not set");
    }
    
    // Reset for new search (but keep position history - it was set before this call)
    m_nodePool.reset();
    m_legalMoves.clear();
    
    // Store root board for incremental operations
    m_rootBoard = board;
    m_rootHalfmoveClock = board.halfmoveClock();
    
    // Add current position to history if not already there
    if (m_positionHistory.empty() || m_positionHistory.back() != board.hash()) {
        m_positionHistory.push_back(board.hash());
    }
    
    // Also keep Game for terminal detection (uses full game rules)
    m_rootGame = std::make_unique<Game>(board);
    m_rootGame->start();
    
    // Create root node
    m_root = m_nodePool.allocate();
    m_root->parent = nullptr;
    m_root->parentEdgeIndex = -1;
    
    // Check for terminal state at root (checkmate/stalemate/draw)
    int rootResult = 0;
    if (isTerminalPosition(m_rootBoard, rootResult)) {
        m_root->isTerminal = true;
        m_root->terminalResult = static_cast<int8_t>(rootResult);
        return {};
    }
    
    // Get legal moves
    m_rootGame->expand();
    m_legalMoves = m_rootGame->getLegalMoveList();
    
    if (m_legalMoves.empty()) {
        return {};
    }
    
    // Initial evaluation of root
    std::vector<const Board*> boards = {&m_rootBoard};
    std::vector<std::vector<CompactMove>> movesList = {m_legalMoves};
    
    auto results = m_evalCallback(boards, movesList);
    
    if (results.empty() || results[0].policy.size() != m_legalMoves.size()) {
        throw std::runtime_error("MCTS: invalid evaluation result - policy size " + 
            std::to_string(results.empty() ? 0 : results[0].policy.size()) + 
            " != legal moves " + std::to_string(m_legalMoves.size()));
    }
    
    // Expand root with priors
    expand(m_root, m_rootBoard, m_legalMoves, results[0].policy);
    m_root->value = results[0].value;
    m_root->visitCount = 1;
    
    // Add Dirichlet noise to root
    if (m_config.addNoise) {
        addDirichletNoise(m_root);
    }
    
    // Run simulations
    int remaining = m_config.numSimulations - 1; // Already did root
    while (remaining > 0) {
        int batchCount = std::min(remaining, m_config.batchSize);
        runBatchedSimulations(batchCount);
        remaining -= batchCount;
    }
    
    // Compute visit distribution
    m_visitDist = m_root->getVisitDistribution(m_config.temperature);
    
    return m_visitDist;
}

void MCTS::runBatchedSimulations(int count) {
    // Clear scratch buffers (but keep capacity)
    m_leafNodes.clear();
    m_leafBoards.clear();
    m_leafDepths.clear();
    
    // FPU reduction (only apply if enabled)
    const float fpuReduction = m_config.useFpu ? m_config.fpuReduction : 0.0f;
    
    // Selection phase - collect leaves using incremental make/unmake
    for (int i = 0; i < count; ++i) {
        // Start from root board and copy position history for this simulation
        Board scratchBoard = m_rootBoard;
        m_undoStack.clear();
        m_scratchHistory = m_positionHistory;  // Copy history for this path
        uint8_t halfmoveClock = m_rootHalfmoveClock;
        
        MCTSNode* leaf = selectWithBoard(scratchBoard, m_undoStack, m_scratchHistory, halfmoveClock);
        int depth = static_cast<int>(m_undoStack.size());
        
        if (leaf->isTerminal) {
            // Terminal node - value is from perspective of side to move at that node
            // terminalResult: +1 = side to move wins, -1 = loses, 0 = draw
            float value = static_cast<float>(leaf->terminalResult);
            backpropagate(leaf, value);
        } else if (leaf->isExpanded) {
            // Already expanded (race condition in parallel) - use stored value
            backpropagate(leaf, leaf->value);
        } else {
            // Need to evaluate - save board state at leaf
            m_leafNodes.push_back(leaf);
            m_leafBoards.push_back(scratchBoard);  // Copy current board state
            m_leafDepths.push_back(depth);
        }
    }
    
    if (m_leafNodes.empty()) {
        return;
    }
    
    // Prepare batch for evaluation
    m_batchBoards.clear();
    m_batchMovesList.clear();
    m_batchBoards.reserve(m_leafNodes.size());
    m_batchMovesList.reserve(m_leafNodes.size());
    
    for (size_t i = 0; i < m_leafBoards.size(); ++i) {
        m_batchBoards.push_back(&m_leafBoards[i]);
        
        // Generate legal moves for this position
        m_scratchMoves.clear();
        generateLegalMoves(m_leafBoards[i], m_scratchMoves);
        m_batchMovesList.push_back(m_scratchMoves);
    }
    
    // Batch evaluation
    auto results = m_evalCallback(m_batchBoards, m_batchMovesList);
    
    // Validate results
    if (results.size() != m_leafNodes.size()) {
        throw std::runtime_error("MCTS batch: wrong number of results - got " + 
            std::to_string(results.size()) + " expected " + std::to_string(m_leafNodes.size()));
    }

    // Expand and backprop
    for (size_t i = 0; i < m_leafNodes.size(); ++i) {
        MCTSNode* node = m_leafNodes[i];
        const auto& moves = m_batchMovesList[i];
        
        if (moves.empty()) {
            // Terminal position (no legal moves) - determine result
            // isTerminalPosition returns result from side-to-move perspective
            node->isTerminal = true;
            int result = 0;
            isTerminalPosition(m_leafBoards[i], result);
            node->terminalResult = static_cast<int8_t>(result);
            
            // Value from perspective of side to move at this position
            float value = static_cast<float>(node->terminalResult);
            backpropagate(node, value);
        } else {
            // Validate policy size
            if (results[i].policy.size() != moves.size()) {
                throw std::runtime_error("MCTS batch: policy size " + 
                    std::to_string(results[i].policy.size()) + 
                    " != moves " + std::to_string(moves.size()) + 
                    " at position " + std::to_string(i));
            }
            // Expand with NN output
            expand(node, m_leafBoards[i], moves, results[i].policy);
            // NN value is from perspective of side to move at this position
            node->value = results[i].value;
            backpropagate(node, results[i].value);
        }
    }
}

MCTSNode* MCTS::selectWithBoard(Board& scratchBoard, std::vector<UndoInfo>& undoStack,
                                   std::vector<uint64_t>& posHistory, uint8_t& halfmoveClock) {
    MCTSNode* node = m_root;
    
    // FPU reduction (only apply if enabled)
    const float fpuReduction = m_config.useFpu ? m_config.fpuReduction : 0.0f;
    
    while (node->isExpanded && !node->isTerminal) {
        // Select best child using UCB with FPU
        int bestIdx = node->selectChild(m_config.cpuct, fpuReduction);
        if (bestIdx < 0 || bestIdx >= static_cast<int>(node->edges.size())) {
            break;
        }
        
        MCTSEdge& edge = node->edges[bestIdx];
        
        // Apply virtual loss
        edge.virtualLossCount.fetch_add(1, std::memory_order_relaxed);
        
        // Make move on board incrementally (with undo info)
        UndoInfo undo = scratchBoard.makeMove(edge.move);
        undoStack.push_back(undo);
        
        // Update half-move clock (reset on pawn move or capture, else increment)
        // The board already tracks this, so just read it
        halfmoveClock = scratchBoard.halfmoveClock();
        
        // Add position to history for repetition detection
        posHistory.push_back(scratchBoard.hash());
        
        // Get or create child node
        if (!edge.child) {
            edge.child = m_nodePool.allocate();
            edge.child->parent = node;
            edge.child->parentEdgeIndex = bestIdx;
            
            // Check for draw conditions at newly created node
            // 1. Threefold repetition
            uint64_t currentHash = scratchBoard.hash();
            int repetitionCount = 0;
            for (size_t h = 0; h < posHistory.size() - 1; ++h) {
                if (posHistory[h] == currentHash) {
                    repetitionCount++;
                    if (repetitionCount >= 2) {  // 2 previous occurrences = 3 total
                        edge.child->isTerminal = true;
                        edge.child->terminalResult = 0;  // Draw
                        break;
                    }
                }
            }
            
            // 2. 50-move rule (100 half-moves without pawn move or capture)
            if (!edge.child->isTerminal && halfmoveClock >= m_config.fiftyMoveLimit) {
                edge.child->isTerminal = true;
                edge.child->terminalResult = 0;  // Draw
            }
            
            // 3. Insufficient material
            if (!edge.child->isTerminal && isInsufficientMaterial(scratchBoard)) {
                edge.child->isTerminal = true;
                edge.child->terminalResult = 0;  // Draw
            }
        }
        
        node = edge.child;
    }
    
    return node;
}

void MCTS::generateLegalMoves(Board& board, std::vector<CompactMove>& moves) const {
    moves.clear();
    
    // Generate pseudo-legal moves directly into scratch buffer
    std::vector<CompactMove> pseudoLegal;
    board.generateMoves(pseudoLegal);
    
    // Filter to legal moves using makeMove/undoMove (no copy per move)
    Color color = board.sideToMove();
    for (const auto& move : pseudoLegal) {
        UndoInfo undo = board.makeMove(move);
        if (!board.isInCheck(color)) {
            moves.push_back(move);
        }
        board.undoMove(undo);
    }
}

bool MCTS::isTerminalPosition(Board& board, int& result) const {
    // Check for 50-move rule (halfmove clock)
    if (board.halfmoveClock() >= m_config.fiftyMoveLimit) {
        result = 0;  // Draw
        return true;
    }
    
    // Check for insufficient material
    if (isInsufficientMaterial(board)) {
        result = 0;  // Draw
        return true;
    }
    
    // Generate legal moves to check for checkmate/stalemate
    std::vector<CompactMove> moves;
    generateLegalMoves(board, moves);
    
    if (!moves.empty()) {
        return false;  // Not terminal - game continues
    }
    
    // No legal moves - check if in check
    Color color = board.sideToMove();
    if (board.isInCheck(color)) {
        // Checkmate - current player (side to move) loses
        // Return from perspective of side to move: -1 = they lose
        result = -1;
    } else {
        // Stalemate - draw
        result = 0;
    }
    return true;
}

bool MCTS::isInsufficientMaterial(const Board& board) const {
    // Count pieces for each side
    int whitePawns = 0, whiteKnights = 0, whiteBishops = 0, whiteRooks = 0, whiteQueens = 0;
    int blackPawns = 0, blackKnights = 0, blackBishops = 0, blackRooks = 0, blackQueens = 0;
    int whiteBishopOnLight = 0, whiteBishopOnDark = 0;
    int blackBishopOnLight = 0, blackBishopOnDark = 0;
    
    const auto& squares = board.squares();
    for (int sq = 0; sq < BOARD_SIZE; ++sq) {
        uint8_t piece = squares[sq];
        if (piece == PIECE_NONE) continue;
        
        int x = sq % BOARD_WIDTH;
        int y = sq / BOARD_WIDTH;
        bool isLightSquare = ((x + y) % 2 == 0);
        
        PieceType type = Board::decodePieceType(piece);
        Color color = Board::decodePieceColor(piece);
        
        if (color == Color::White) {
            switch (type) {
                case PieceType::pawn: whitePawns++; break;
                case PieceType::knight: whiteKnights++; break;
                case PieceType::bishop: 
                    whiteBishops++; 
                    if (isLightSquare) whiteBishopOnLight++;
                    else whiteBishopOnDark++;
                    break;
                case PieceType::rook: whiteRooks++; break;
                case PieceType::queen: whiteQueens++; break;
                default: break;
            }
        } else {
            switch (type) {
                case PieceType::pawn: blackPawns++; break;
                case PieceType::knight: blackKnights++; break;
                case PieceType::bishop: 
                    blackBishops++; 
                    if (isLightSquare) blackBishopOnLight++;
                    else blackBishopOnDark++;
                    break;
                case PieceType::rook: blackRooks++; break;
                case PieceType::queen: blackQueens++; break;
                default: break;
            }
        }
    }
    
    int whiteMajor = whiteRooks + whiteQueens;
    int blackMajor = blackRooks + blackQueens;
    int whiteMinor = whiteKnights + whiteBishops;
    int blackMinor = blackKnights + blackBishops;
    
    // If either side has pawns, queens, or rooks, there's sufficient material
    if (whitePawns > 0 || blackPawns > 0) return false;
    if (whiteQueens > 0 || blackQueens > 0) return false;
    if (whiteRooks > 0 || blackRooks > 0) return false;
    
    // King vs King
    if (whiteMinor == 0 && blackMinor == 0) return true;
    
    // King + minor vs King
    if (whiteMinor == 0 && blackMinor == 1) return true;
    if (whiteMinor == 1 && blackMinor == 0) return true;
    
    // King + Bishop vs King + Bishop (same color bishops)
    if (whiteBishops == 1 && blackBishops == 1 && whiteKnights == 0 && blackKnights == 0) {
        // Check if bishops are on same color squares
        bool whiteBishopLight = whiteBishopOnLight > 0;
        bool blackBishopLight = blackBishopOnLight > 0;
        if (whiteBishopLight == blackBishopLight) {
            return true;  // Same color bishops - draw
        }
    }
    
    return false;
}

void MCTS::expand(MCTSNode* node, const Board& board, 
                   const std::vector<CompactMove>& moves,
                   const std::vector<float>& priors) {
    if (node->isExpanded) return;
    
    node->edges.reserve(moves.size());
    for (size_t i = 0; i < moves.size(); ++i) {
        float prior = (i < priors.size()) ? priors[i] : (1.0f / moves.size());
        node->edges.emplace_back(moves[i], prior);
    }
    
    node->isExpanded = true;
}

void MCTS::backpropagate(MCTSNode* node, float value) {
    // Value is from perspective of player who just moved to reach this node
    // Need to negate at each level as we go up
    
    while (node != nullptr) {
        node->visitCount.fetch_add(1, std::memory_order_relaxed);
        // Track node's mean Q-value for FPU computation
        node->addValue(value);
        
        if (node->parent != nullptr && node->parentEdgeIndex >= 0) {
            MCTSEdge& parentEdge = node->parent->edges[node->parentEdgeIndex];
            parentEdge.visitCount.fetch_add(1, std::memory_order_relaxed);
            
            // Add value using fixed-point atomic
            parentEdge.addValue(value);
            
            // Remove virtual loss
            parentEdge.virtualLossCount.fetch_sub(1, std::memory_order_relaxed);
        }
        
        node = node->parent;
        value = -value; // Negate for parent's perspective
    }
}

void MCTS::addDirichletNoise(MCTSNode* root) {
    if (root->edges.empty()) return;
    
    const size_t numEdges = root->edges.size();
    
    // Use pre-allocated noise buffer
    m_dirichletNoise.resize(numEdges);
    
    // Generate Dirichlet noise using gamma distribution
    std::gamma_distribution<float> gamma(m_config.dirichletAlpha, 1.0f);
    float noiseSum = 0.0f;
    
    for (size_t i = 0; i < numEdges; ++i) {
        m_dirichletNoise[i] = gamma(m_rng);
        noiseSum += m_dirichletNoise[i];
    }
    
    // Normalize noise
    if (noiseSum > 0.0f) {
        const float invSum = 1.0f / noiseSum;
        for (float& n : m_dirichletNoise) n *= invSum;
    }
    
    // Mix noise with priors
    const float eps = m_config.dirichletEps;
    const float oneMinusEps = 1.0f - eps;
    for (size_t i = 0; i < numEdges; ++i) {
        root->edges[i].prior = oneMinusEps * root->edges[i].prior + eps * m_dirichletNoise[i];
    }
}

float MCTS::evaluateTerminal(const Game& game) const {
    GameState state = game.getGameState();
    if (state == GameState::WhiteVictory) return 1.0f;
    if (state == GameState::BlackVictory) return -1.0f;
    return 0.0f;
}

CompactMove MCTS::selectMove(float temperature) {
    if (m_legalMoves.empty() || !m_root || m_root->edges.empty()) {
        throw std::runtime_error("MCTS: no moves available");
    }
    
    int idx = m_root->selectMove(temperature, m_rng);
    return m_root->edges[idx].move;
}

std::vector<float> MCTS::getFullPolicy() const {
    if (m_legalMoves.empty() || m_visitDist.empty()) {
        return std::vector<float>(MoveEncoder::POLICY_SIZE, 0.0f);
    }
    return MoveEncoder::toFullPolicy(m_legalMoves, m_visitDist);
}

} // namespace mcts
