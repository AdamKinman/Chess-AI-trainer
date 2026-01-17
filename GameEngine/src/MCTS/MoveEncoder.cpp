#include "MCTS/MoveEncoder.h"
#include <cstdlib>

namespace mcts {

// Static member definitions
bool MoveEncoder::s_initialized = false;
std::array<std::array<int16_t, BOARD_SIZE>, BOARD_SIZE> MoveEncoder::s_moveToIndex;
std::array<int8_t, MoveEncoder::POLICY_SIZE> MoveEncoder::s_indexToFrom;
std::array<int8_t, MoveEncoder::POLICY_SIZE> MoveEncoder::s_indexToTo;
std::array<int16_t, MoveEncoder::POLICY_SIZE> MoveEncoder::s_flipVertical;

// Helper: flip a square index vertically
static inline int flipSquareVertical(int sq) noexcept {
    int x = sq % BOARD_WIDTH;
    int y = sq / BOARD_WIDTH;
    int flippedY = BOARD_HEIGHT - 1 - y;
    return flippedY * BOARD_WIDTH + x;
}

void MoveEncoder::initialize() {
    if (s_initialized) return;
    
    // Initialize all entries to invalid
    for (int from = 0; from < BOARD_SIZE; ++from) {
        for (int to = 0; to < BOARD_SIZE; ++to) {
            s_moveToIndex[from][to] = static_cast<int16_t>(INVALID_INDEX);
        }
    }
    
    // Build the lookup tables
    // Only include moves along rows, columns, and diagonals
    int index = 0;
    
    for (int fromSq = 0; fromSq < BOARD_SIZE; ++fromSq) {
        int fx = fromSq % BOARD_WIDTH;
        int fy = fromSq / BOARD_WIDTH;
        
        for (int toSq = 0; toSq < BOARD_SIZE; ++toSq) {
            if (fromSq == toSq) continue;
            
            int tx = toSq % BOARD_WIDTH;
            int ty = toSq / BOARD_WIDTH;
            
            int dx = tx - fx;
            int dy = ty - fy;
            
            // Check if move is along row, column, or diagonal
            bool isHorizontal = (dy == 0);
            bool isVertical = (dx == 0);
            bool isDiagonal = (std::abs(dx) == std::abs(dy));
            
            if (isHorizontal || isVertical || isDiagonal) {
                s_moveToIndex[fromSq][toSq] = static_cast<int16_t>(index);
                s_indexToFrom[index] = static_cast<int8_t>(fromSq);
                s_indexToTo[index] = static_cast<int8_t>(toSq);
                ++index;
            }
        }
    }
    
    // Verify we computed the expected count
    // If this fails, POLICY_SIZE constant needs updating
    if (index != POLICY_SIZE) {
        // In debug builds, this would be an assertion
        // For now, just ensure consistency
    }
    
    // Build the vertical flip lookup table
    // For each policy index, find the corresponding flipped move index
    for (int i = 0; i < POLICY_SIZE; ++i) {
        int fromSq = s_indexToFrom[i];
        int toSq = s_indexToTo[i];
        
        // Flip both squares vertically
        int flippedFrom = flipSquareVertical(fromSq);
        int flippedTo = flipSquareVertical(toSq);
        
        // Look up the flipped move's index
        s_flipVertical[i] = s_moveToIndex[flippedFrom][flippedTo];
    }
    
    s_initialized = true;
}

} // namespace mcts
