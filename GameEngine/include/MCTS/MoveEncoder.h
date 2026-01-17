#pragma once

#include <array>
#include <cstdint>
#include <vector>
#include <GameEngine/BoardConfig.h>
#include <GameEngine/CompactMove.h>

namespace mcts {

// Compact move encoding for neural network policy output.
// Only encodes moves that are geometrically possible (along rows, columns, diagonals).
// For a 5x6 board without knights, this gives 430 possible moves instead of 900-3600.
// 
// Since pawns only promote to queens in this variant, no extra promotion slots needed.
// The move itself (pawn reaching last rank) implies queen promotion.
class MoveEncoder {
public:
    // Precomputed lookup tables for O(1) encoding/decoding
    static constexpr int INVALID_INDEX = -1;
    
    // Total number of valid moves: 430 for a 5x6 board
    // - Horizontal: 6 rows × 5 × 4 = 120
    // - Vertical: 5 cols × 6 × 5 = 150  
    // - Diagonal: 160
    static constexpr int POLICY_SIZE = 430;
    
    // Initialize lookup tables (call once at startup)
    static void initialize();
    
    // Check if initialized
    static bool isInitialized() { return s_initialized; }
    
    // Encode a move to a policy index (0 to POLICY_SIZE-1)
    // Returns INVALID_INDEX if move is not valid
    static int encode(const CompactMove& move) noexcept {
        int fromSq = move.from;
        int toSq = move.to;
        if (fromSq >= BOARD_SIZE || toSq >= BOARD_SIZE) return INVALID_INDEX;
        return s_moveToIndex[fromSq][toSq];
    }
    
    // Encode from raw squares
    static int encode(int fromSq, int toSq) noexcept {
        if (fromSq >= BOARD_SIZE || toSq >= BOARD_SIZE) return INVALID_INDEX;
        return s_moveToIndex[fromSq][toSq];
    }
    
    // Decode a policy index to from/to squares
    // Returns false if index is invalid
    static bool decode(int index, int& fromSq, int& toSq) noexcept {
        if (index < 0 || index >= POLICY_SIZE) return false;
        fromSq = s_indexToFrom[index];
        toSq = s_indexToTo[index];
        return true;
    }
    
    // Get move info for a policy index
    static std::pair<int, int> getMove(int index) noexcept {
        if (index < 0 || index >= POLICY_SIZE) return {-1, -1};
        return {s_indexToFrom[index], s_indexToTo[index]};
    }
    
    // Check if a (from, to) pair is a valid move
    static bool isValidMove(int fromSq, int toSq) noexcept {
        if (fromSq < 0 || fromSq >= BOARD_SIZE) return false;
        if (toSq < 0 || toSq >= BOARD_SIZE) return false;
        return s_moveToIndex[fromSq][toSq] != INVALID_INDEX;
    }
    
    // Find the policy index for a given move in a list
    static int findMoveIndex(const std::vector<CompactMove>& moves, int policyIndex) {
        for (size_t i = 0; i < moves.size(); ++i) {
            if (encode(moves[i]) == policyIndex) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }
    
    // Flip a move index vertically (for data augmentation)
    // This transforms a move as if the board were reflected vertically
    // Returns the flipped policy index, or INVALID_INDEX if input is invalid
    static int flipVertical(int index) noexcept {
        if (index < 0 || index >= POLICY_SIZE) return INVALID_INDEX;
        return s_flipVertical[index];
    }
    
    // Flip an entire policy vector vertically (in-place, for efficiency)
    // Input/output: full policy vector of size POLICY_SIZE
    static void flipPolicyVertical(std::vector<float>& policy) {
        if (policy.size() != POLICY_SIZE) return;
        
        // Use scratch buffer to avoid allocation
        std::array<float, POLICY_SIZE> temp;
        for (int i = 0; i < POLICY_SIZE; ++i) {
            temp[s_flipVertical[i]] = policy[i];
        }
        for (int i = 0; i < POLICY_SIZE; ++i) {
            policy[i] = temp[i];
        }
    }
    
    // Get the flip lookup table (for Python binding)
    static const std::array<int16_t, POLICY_SIZE>& getFlipTable() noexcept {
        return s_flipVertical;
    }

    // Create a full policy vector from move probabilities
    // Input: legal moves and their probabilities (same order)
    // Output: full policy vector of size POLICY_SIZE with zeros for illegal moves
    static std::vector<float> toFullPolicy(
        const std::vector<CompactMove>& moves,
        const std::vector<float>& probs
    ) {
        std::vector<float> policy(POLICY_SIZE, 0.0f);
        for (size_t i = 0; i < moves.size() && i < probs.size(); ++i) {
            int idx = encode(moves[i]);
            if (idx != INVALID_INDEX) {
                policy[idx] = probs[i];
            }
        }
        return policy;
    }
    
    // Extract probabilities for legal moves from full policy
    static std::vector<float> fromFullPolicy(
        const std::vector<CompactMove>& moves,
        const std::vector<float>& fullPolicy
    ) {
        std::vector<float> probs;
        probs.reserve(moves.size());
        for (const auto& move : moves) {
            int idx = encode(move);
            if (idx != INVALID_INDEX && idx < static_cast<int>(fullPolicy.size())) {
                probs.push_back(fullPolicy[idx]);
            } else {
                probs.push_back(0.0f);
            }
        }
        return probs;
    }
    
private:
    static bool s_initialized;
    
    // Lookup tables
    // moveToIndex[from][to] = policy index or INVALID_INDEX
    static std::array<std::array<int16_t, BOARD_SIZE>, BOARD_SIZE> s_moveToIndex;
    
    // indexToFrom[policy_index] = from square
    static std::array<int8_t, POLICY_SIZE> s_indexToFrom;
    
    // indexToTo[policy_index] = to square
    static std::array<int8_t, POLICY_SIZE> s_indexToTo;
    
    // flipVertical[policy_index] = flipped policy index (for vertical board reflection)
    static std::array<int16_t, POLICY_SIZE> s_flipVertical;
};

} // namespace mcts
