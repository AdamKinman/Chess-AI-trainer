#pragma once

#include <memory>
#include <vector>

#include <GameEngine/Board.h>
#include <GameEngine/CompactMove.h>
#include <GameEngine/GameNode.h>
#include <GameEngine/GameState.h>

// High-performance Game class for MCTS and self-play.
// Uses incremental move/undo instead of copying, flat child storage,
// and Zobrist hashing for fast repetition detection.
class Game {
public:
    // Create game with default starting position
    explicit Game(bool defaultStart = true);

    // Create game with custom board
    explicit Game(Board board);

    // Start the game (transitions from NotStarted to Ongoing)
    void start();

    // Current state access
    GameState getGameState() const noexcept;
    int getTurn() const noexcept;
    Color getTurnColor() const noexcept;
    const Board& getBoard() const noexcept;
    uint64_t getHash() const noexcept;

    // Move validation and execution
    bool isValidMove(const CompactMove& move);
    bool isValidMove(int fx, int fy, int tx, int ty);

    void playMove(const CompactMove& move);
    void playMove(int fx, int fy, int tx, int ty);

    // Undo last move (returns to parent node)
    void undoLastMove();

    // Check detection
    bool isInCheck(Color color) const;
    bool isInCheck() const; // Current side to move

    // Piece queries
    bool hasPieceAt(int x, int y) const;
    uint8_t getPieceCodeAt(int x, int y) const;

    // Expansion - generates all legal moves as child nodes
    void expand();
    bool isExpanded() const noexcept;

    // Get all legal moves from current position
    const std::vector<ChildNode>& getLegalMoves() const;
    std::vector<CompactMove> getLegalMoveList() const;

    // Tree navigation
    GameNode* getCurrentNode() noexcept { return m_currentNode; }
    const GameNode* getCurrentNode() const noexcept { return m_currentNode; }

    void setCurrentNode(GameNode* node);
    void makeRoot(); // Detach current node from parent (for MCTS)

    // Board dimensions
    static constexpr int getBoardWidth() noexcept { return BOARD_WIDTH; }
    static constexpr int getBoardHeight() noexcept { return BOARD_HEIGHT; }

    // Memory management for node pool (optional optimization)
    void releaseUnusedNodes();

private:
    std::unique_ptr<GameNode> m_rootNode;
    GameNode* m_currentNode;

    // Node pool for memory reuse
    std::vector<std::unique_ptr<GameNode>> m_nodePool;

    // Create a new child node (may use pool)
    GameNode* createChildNode(GameNode* parent, const CompactMove& move);

    // Generate legal moves (filters pseudo-legal by legality)
    void generateLegalMoves(std::vector<CompactMove>& moves) const;

    // Check if a move leaves own king in check
    bool leavesKingInCheck(const CompactMove& move) const;

    // Update game state after expansion (checkmate/stalemate detection)
    void updateGameState();
};
