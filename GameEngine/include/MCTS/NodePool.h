#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "MCTSNode.h"

namespace mcts {

// Arena allocator for MCTS nodes
// Avoids per-node malloc/free overhead during search
class NodePool {
public:
    explicit NodePool(size_t initialCapacity = 10000);
    ~NodePool() = default;
    
    // Non-copyable, movable
    NodePool(const NodePool&) = delete;
    NodePool& operator=(const NodePool&) = delete;
    NodePool(NodePool&&) = default;
    NodePool& operator=(NodePool&&) = default;
    
    // Allocate a new node (returns pointer, pool owns memory)
    MCTSNode* allocate();
    
    // Reset pool for reuse (invalidates all previous allocations)
    void reset();
    
    // Statistics
    size_t size() const noexcept { return m_used; }
    size_t capacity() const noexcept { return m_capacity; }
    
private:
    void grow();
    
    // Nodes stored in contiguous blocks
    struct Block {
        std::unique_ptr<MCTSNode[]> nodes;
        size_t size;
    };
    
    std::vector<Block> m_blocks;
    size_t m_capacity{0};
    size_t m_used{0};
    size_t m_currentBlock{0};
    size_t m_posInBlock{0};
};

} // namespace mcts
