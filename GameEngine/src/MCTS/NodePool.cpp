#include "MCTS/NodePool.h"

#include <algorithm>
#include <new>

namespace mcts {

NodePool::NodePool(size_t initialCapacity) {
    // Allocate initial block
    m_blocks.emplace_back();
    m_blocks.back().nodes = std::make_unique<MCTSNode[]>(initialCapacity);
    m_blocks.back().size = initialCapacity;
    m_capacity = initialCapacity;
    m_used = 0;
    m_currentBlock = 0;
    m_posInBlock = 0;
}

MCTSNode* NodePool::allocate() {
    // Check if current block has space
    if (m_posInBlock >= m_blocks[m_currentBlock].size) {
        // Move to next block or grow
        if (m_currentBlock + 1 >= m_blocks.size()) {
            grow();
        }
        ++m_currentBlock;
        m_posInBlock = 0;
    }
    
    // Get node from current position
    MCTSNode* node = &m_blocks[m_currentBlock].nodes[m_posInBlock];
    ++m_posInBlock;
    ++m_used;
    
    // Placement new to reinitialize
    new (node) MCTSNode();
    
    return node;
}

void NodePool::reset() {
    // Only clear nodes that were actually used (not all allocated nodes)
    // This is a significant performance improvement over clearing everything
    size_t remaining = m_used;
    for (size_t bi = 0; bi <= m_currentBlock && remaining > 0; ++bi) {
        size_t toClear = std::min(remaining, m_blocks[bi].size);
        for (size_t i = 0; i < toClear; ++i) {
            // Just clear() without shrink_to_fit() to keep capacity for reuse
            m_blocks[bi].nodes[i].edges.clear();
        }
        remaining -= toClear;
    }
    
    m_used = 0;
    m_currentBlock = 0;
    m_posInBlock = 0;
}

void NodePool::grow() {
    // Double the size of the last block
    size_t newSize = m_blocks.back().size * 2;
    m_blocks.emplace_back();
    m_blocks.back().nodes = std::make_unique<MCTSNode[]>(newSize);
    m_blocks.back().size = newSize;
    m_capacity += newSize;
}

} // namespace mcts
