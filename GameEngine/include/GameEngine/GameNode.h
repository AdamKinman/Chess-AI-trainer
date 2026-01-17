#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include <GameEngine/Board.h>
#include <GameEngine/CompactMove.h>
#include <GameEngine/GameState.h>
#include <GameEngine/RulesState.h>

// Forward declaration
class GameNode;

// Child node entry - compact storage for MCTS
struct ChildNode {
    CompactMove move;           // Move that leads to this child
    GameNode* node;          // Pointer to child node (may be null if not yet created)

    ChildNode() noexcept : move(), node(nullptr) {}
    ChildNode(const CompactMove& m, GameNode* n = nullptr) noexcept : move(m), node(n) {}
};

// High-performance game tree node for MCTS
class GameNode {
public:
    // Disable copy to prevent accidental expensive copies
    GameNode(const GameNode&) = delete;
    GameNode& operator=(const GameNode&) = delete;

    // Allow move semantics
    GameNode(GameNode&&) = default;
    GameNode& operator=(GameNode&&) = default;

    // Construct root node
    explicit GameNode(Board board = Board(), bool initRules = true);

    // Construct child node from parent by playing a move
    GameNode(GameNode* parent, const CompactMove& move);

    ~GameNode() = default;

    // State access
    GameState getState() const noexcept { return m_state; }
    void setState(GameState s) noexcept { m_state = s; }

    int getTurn() const noexcept { return m_turn; }
    Color getTurnColor() const noexcept { return m_board.sideToMove(); }

    const Board& getBoard() const noexcept { return m_board; }
    Board& getBoardMut() noexcept { return m_board; }

    const RulesState& getRulesState() const noexcept { return m_rulesState; }
    RulesState& getRulesStateMut() noexcept { return m_rulesState; }

    uint64_t getHash() const noexcept { return m_board.hash(); }

    // Tree navigation
    GameNode* getParent() const noexcept { return m_parent; }
    bool hasParent() const noexcept { return m_parent != nullptr; }
    void removeParent() noexcept { m_parent = nullptr; }

    const CompactMove& getToMove() const noexcept { return m_toMove; }

    // Expansion
    bool isExpanded() const noexcept { return m_expanded; }
    void setExpanded(bool v) noexcept { m_expanded = v; }

    // Children (flat vector for cache efficiency)
    const std::vector<ChildNode>& getChildren() const noexcept { return m_children; }
    std::vector<ChildNode>& getChildrenMut() noexcept { return m_children; }

    void addChild(const CompactMove& move, GameNode* child = nullptr) {
        m_children.emplace_back(move, child);
    }

    // Find child by move
    GameNode* getChild(const CompactMove& move) const;
    bool hasChild(const CompactMove& move) const;

    // Repetition detection via hash history
    int getRepetitionCount() const;
    void addToHistory(uint64_t hash);

    // For threefold repetition: track position hashes up the tree
    const std::unordered_map<uint64_t, int>& getPositionCounts() const noexcept {
        return m_positionCounts;
    }

private:
    Board m_board;
    RulesState m_rulesState;
    GameState m_state;
    int m_turn;
    CompactMove m_toMove;
    GameNode* m_parent;
    std::vector<ChildNode> m_children;
    std::unordered_map<uint64_t, int> m_positionCounts; // For threefold repetition
    bool m_expanded;
};
