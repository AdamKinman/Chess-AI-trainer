#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include <GameEngine/CompactMove.h>

namespace mcts {

// Forward declaration
struct MCTSNode;

// Edge in the MCTS tree - represents a move from parent to child
// 
// Performance notes:
// - Uses fixed-point arithmetic for atomic value updates (×10000 for precision)
// - Removed alignas(64) to reduce memory waste - cache line conflicts are 
//   acceptable since we're primarily single-threaded with Python GIL
// - Virtual loss is used for potential parallel MCTS but kept lightweight
struct MCTSEdge {
    CompactMove move;                        // The move this edge represents
    float prior{0.0f};                       // P(s,a) from neural network
    std::atomic<int32_t> visitCount{0};      // N(s,a)
    std::atomic<int32_t> totalValueX10000{0};// W(s,a) * 10000 (higher precision fixed-point)
    std::atomic<int32_t> virtualLossCount{0};// For parallel MCTS
    MCTSNode* child{nullptr};                // Child node (null until expanded)
    
    MCTSEdge() = default;
    MCTSEdge(const CompactMove& m, float p) : move(m), prior(p) {}
    
    // Move constructor (atomics aren't copyable but we can move the values)
    MCTSEdge(MCTSEdge&& other) noexcept
        : move(other.move)
        , prior(other.prior)
        , visitCount(other.visitCount.load(std::memory_order_relaxed))
        , totalValueX10000(other.totalValueX10000.load(std::memory_order_relaxed))
        , virtualLossCount(other.virtualLossCount.load(std::memory_order_relaxed))
        , child(other.child)
    {
        other.child = nullptr;
    }
    
    // Move assignment operator
    MCTSEdge& operator=(MCTSEdge&& other) noexcept {
        if (this != &other) {
            move = other.move;
            prior = other.prior;
            visitCount.store(other.visitCount.load(std::memory_order_relaxed), std::memory_order_relaxed);
            totalValueX10000.store(other.totalValueX10000.load(std::memory_order_relaxed), std::memory_order_relaxed);
            virtualLossCount.store(other.virtualLossCount.load(std::memory_order_relaxed), std::memory_order_relaxed);
            child = other.child;
            other.child = nullptr;
        }
        return *this;
    }
    
    // Explicitly delete copy operations
    MCTSEdge(const MCTSEdge&) = delete;
    MCTSEdge& operator=(const MCTSEdge&) = delete;
    
    // Fixed-point scaling factor for value storage
    static constexpr float VALUE_SCALE = 10000.0f;
    static constexpr float INV_VALUE_SCALE = 1.0f / 10000.0f;
    
    // Mean action value Q(s,a) = W(s,a) / N(s,a)
    float meanValue() const noexcept {
        int n = visitCount.load(std::memory_order_relaxed);
        int vl = virtualLossCount.load(std::memory_order_relaxed);
        int effectiveN = n + vl;
        if (effectiveN == 0) return 0.0f;
        float w = totalValueX10000.load(std::memory_order_relaxed) * INV_VALUE_SCALE;
        return (w - static_cast<float>(vl)) / static_cast<float>(effectiveN);
    }
    
    // UCB score for selection (optimized with fewer divisions)
    // parentValue is used for FPU (First Play Urgency) when node is unvisited
    float ucbScore(float cpuct, int parentVisits, float parentValue = 0.0f, float fpuReduction = 0.0f) const noexcept {
        int n = visitCount.load(std::memory_order_relaxed);
        int vl = virtualLossCount.load(std::memory_order_relaxed);
        float effectiveN = static_cast<float>(n + vl);
        
        // Q value with FPU for unvisited nodes
        float q;
        if (effectiveN > 0.0f) {
            float w = totalValueX10000.load(std::memory_order_relaxed) * INV_VALUE_SCALE;
            q = (w - static_cast<float>(vl)) / effectiveN;
        } else {
            // FPU: Use parent's value minus reduction for unvisited children
            // This encourages exploring promising moves (high prior) before random ones
            q = parentValue - fpuReduction;
        }
        
        // U value (exploration bonus)
        float u = cpuct * prior * std::sqrt(static_cast<float>(parentVisits)) / (1.0f + effectiveN);
        
        return q + u;
    }
    
    // Add value to total (thread-safe) with higher precision
    void addValue(float value) noexcept {
        int valueScaled = static_cast<int>(value * VALUE_SCALE);
        totalValueX10000.fetch_add(valueScaled, std::memory_order_relaxed);
    }
};

// Node in the MCTS tree
struct MCTSNode {
    // Edges to children (one per legal move)
    std::vector<MCTSEdge> edges;
    
    // Statistics
    std::atomic<int32_t> visitCount{0};
    std::atomic<int32_t> totalValueX10000{0};  // Sum of backpropagated values (fixed-point)
    float value{0.0f};              // V(s) from neural network (for leaf evaluation)
    
    // State flags
    bool isExpanded{false};
    bool isTerminal{false};
    int8_t terminalResult{0};       // +1 white wins, -1 black wins, 0 draw
    
    // Parent info for backpropagation
    MCTSNode* parent{nullptr};
    int parentEdgeIndex{-1};
    
    MCTSNode() = default;
    
    // Fixed-point scaling factor (same as edge)
    static constexpr float VALUE_SCALE = 10000.0f;
    static constexpr float INV_VALUE_SCALE = 1.0f / 10000.0f;
    
    // Get mean Q-value for this node (average of backpropagated values)
    float meanQValue() const noexcept {
        int n = visitCount.load(std::memory_order_relaxed);
        if (n == 0) return value;  // Fall back to NN value if not visited
        float w = totalValueX10000.load(std::memory_order_relaxed) * INV_VALUE_SCALE;
        return w / static_cast<float>(n);
    }
    
    // Add value during backpropagation
    void addValue(float v) noexcept {
        int valueScaled = static_cast<int>(v * VALUE_SCALE);
        totalValueX10000.fetch_add(valueScaled, std::memory_order_relaxed);
    }
    
    // Select best child using UCB formula with FPU (First Play Urgency)
    // fpuReduction: reduction from parent's mean Q-value for unvisited children
    int selectChild(float cpuct, float fpuReduction = 0.0f) const {
        if (edges.empty()) return -1;
        
        int parentN = visitCount.load(std::memory_order_relaxed);
        // Use mean Q-value from backpropagation for FPU, not static NN value
        float parentQValue = meanQValue();
        
        int bestIdx = 0;
        float bestScore = edges[0].ucbScore(cpuct, parentN, parentQValue, fpuReduction);
        
        for (size_t i = 1; i < edges.size(); ++i) {
            float score = edges[i].ucbScore(cpuct, parentN, parentQValue, fpuReduction);
            if (score > bestScore) {
                bestScore = score;
                bestIdx = static_cast<int>(i);
            }
        }
        return bestIdx;
    }
    
    // Get visit count distribution (for policy target)
    std::vector<float> getVisitDistribution(float temperature = 1.0f) const {
        std::vector<float> dist(edges.size());
        
        if (edges.empty()) return dist;
        
        // Use argmax for very low temperatures to avoid numerical overflow
        // (pow(n, 1/temp) overflows for temp < ~0.1 when n > 1)
        if (temperature < 0.1f) {
            // Argmax - pick most visited
            int bestIdx = 0;
            int bestN = edges[0].visitCount.load(std::memory_order_relaxed);
            for (size_t i = 1; i < edges.size(); ++i) {
                int n = edges[i].visitCount.load(std::memory_order_relaxed);
                if (n > bestN) {
                    bestN = n;
                    bestIdx = static_cast<int>(i);
                }
            }
            std::fill(dist.begin(), dist.end(), 0.0f);
            dist[bestIdx] = 1.0f;
        } else {
            // Softmax with temperature
            float sum = 0.0f;
            for (size_t i = 0; i < edges.size(); ++i) {
                int n = edges[i].visitCount.load(std::memory_order_relaxed);
                dist[i] = std::pow(static_cast<float>(n), 1.0f / temperature);
                sum += dist[i];
            }
            if (sum > 0.0f && std::isfinite(sum)) {
                for (float& d : dist) d /= sum;
            } else {
                // Fallback to argmax if overflow occurred
                int bestIdx = 0;
                int bestN = edges[0].visitCount.load(std::memory_order_relaxed);
                for (size_t i = 1; i < edges.size(); ++i) {
                    int n = edges[i].visitCount.load(std::memory_order_relaxed);
                    if (n > bestN) {
                        bestN = n;
                        bestIdx = static_cast<int>(i);
                    }
                }
                std::fill(dist.begin(), dist.end(), 0.0f);
                dist[bestIdx] = 1.0f;
            }
        }
        return dist;
    }
    
    // Select move based on visit distribution
    int selectMove(float temperature, std::mt19937& rng) const {
        auto dist = getVisitDistribution(temperature);
        
        if (temperature < 0.01f) {
            // Deterministic - return argmax
            return static_cast<int>(std::max_element(dist.begin(), dist.end()) - dist.begin());
        }
        
        // Sample from distribution
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        float r = uniform(rng);
        float cumsum = 0.0f;
        for (size_t i = 0; i < dist.size(); ++i) {
            cumsum += dist[i];
            if (r <= cumsum) {
                return static_cast<int>(i);
            }
        }
        return static_cast<int>(dist.size() - 1);
    }
};

} // namespace mcts
