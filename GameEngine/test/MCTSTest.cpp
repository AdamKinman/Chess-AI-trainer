#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include <random>

#include <GameEngine/Board.h>
#include <GameEngine/Game.h>

#include <MCTS/MCTS.h>
#include <MCTS/MoveEncoder.h>
#include <MCTS/NodePool.h>
#include <MCTS/SelfPlayWorker.h>
#include <MCTS/Types.h>

using namespace mcts;

// Test counters
static int g_passed = 0;
static int g_failed = 0;

#define TEST(name) static void test_##name()
#define RUN_TEST(name) do { \
    std::cout << "Running " << #name << "... "; \
    try { \
        test_##name(); \
        std::cout << "[PASS]" << std::endl; \
        ++g_passed; \
    } catch (const std::exception& e) { \
        std::cout << "[FAIL] " << e.what() << std::endl; \
        ++g_failed; \
    } \
} while(0)

#define ASSERT(cond) do { \
    if (!(cond)) { \
        throw std::runtime_error("Assertion failed: " #cond); \
    } \
} while(0)

#define ASSERT_EQ(a, b) do { \
    if ((a) != (b)) { \
        throw std::runtime_error("Assertion failed: " #a " != " #b); \
    } \
} while(0)

// ============================================================================
// NodePool tests
// ============================================================================

TEST(NodePool_AllocateAndReset) {
    NodePool pool(100);
    
    ASSERT_EQ(pool.size(), 0);
    ASSERT(pool.capacity() >= 100);
    
    // Allocate some nodes
    MCTSNode* n1 = pool.allocate();
    MCTSNode* n2 = pool.allocate();
    MCTSNode* n3 = pool.allocate();
    
    ASSERT(n1 != nullptr);
    ASSERT(n2 != nullptr);
    ASSERT(n3 != nullptr);
    ASSERT(n1 != n2);
    ASSERT(n2 != n3);
    ASSERT_EQ(pool.size(), 3);
    
    // Reset
    pool.reset();
    ASSERT_EQ(pool.size(), 0);
    
    // Can reallocate
    MCTSNode* n4 = pool.allocate();
    ASSERT(n4 != nullptr);
    ASSERT_EQ(pool.size(), 1);
}

TEST(NodePool_GrowsWhenFull) {
    NodePool pool(10);
    
    // Allocate more than initial capacity
    for (int i = 0; i < 25; ++i) {
        MCTSNode* n = pool.allocate();
        ASSERT(n != nullptr);
    }
    
    ASSERT_EQ(pool.size(), 25);
    ASSERT(pool.capacity() >= 25);
}

// ============================================================================
// MoveEncoder tests
// ============================================================================

TEST(MoveEncoder_EncodeDecodeRoundTrip) {
    // Initialize encoder
    MoveEncoder::initialize();
    
    // Simple move - vertical move from sq 0 to sq 5 (same column)
    CompactMove move1(uint8_t(0), uint8_t(5), uint8_t(0), uint8_t(0));
    int encoded1 = MoveEncoder::encode(move1);
    
    ASSERT(encoded1 >= 0);  // Should be a valid encoding
    ASSERT(encoded1 < MoveEncoder::POLICY_SIZE);
    
    int fromSq, toSq;
    bool valid = MoveEncoder::decode(encoded1, fromSq, toSq);
    
    ASSERT(valid);
    ASSERT_EQ(fromSq, 0);
    ASSERT_EQ(toSq, 5);
}

TEST(MoveEncoder_PromotionEncoding) {
    // Promotion move (queen promotion) - all promotions share same policy index
    // since pawns only promote to queens in this variant
    CompactMove promoMove(uint8_t(0), uint8_t(5), CompactMove::FLAG_PROMOTION, PIECE_QUEEN);
    int encoded = MoveEncoder::encode(promoMove);
    
    // Should map to the same index as a non-promotion move with same from/to
    // since promotion type is ignored (pawns only promote to queens)
    ASSERT(encoded >= 0);
    ASSERT(encoded < MoveEncoder::POLICY_SIZE);
    
    // Verify it decodes back correctly
    int fromSq, toSq;
    ASSERT(MoveEncoder::decode(encoded, fromSq, toSq));
    ASSERT_EQ(fromSq, 0);
    ASSERT_EQ(toSq, 5);
}

TEST(MoveEncoder_FlipVertical) {
    // Test vertical flip of moves
    // Square layout for 5x6 board:
    // Row 0 (y=0): 0  1  2  3  4
    // Row 1 (y=1): 5  6  7  8  9
    // ...
    // Row 5 (y=5): 25 26 27 28 29
    
    // Vertical flip: y -> (5 - y), so:
    // Row 0 <-> Row 5: sq 0 <-> sq 25, sq 1 <-> sq 26, etc.
    
    // Test move from sq 0 to sq 5 (y=0 to y=1, vertical move)
    // Flipped: sq 25 to sq 20 (y=5 to y=4)
    int origIdx = MoveEncoder::encode(0, 5);
    ASSERT(origIdx != MoveEncoder::INVALID_INDEX);
    
    int flippedIdx = MoveEncoder::flipVertical(origIdx);
    ASSERT(flippedIdx != MoveEncoder::INVALID_INDEX);
    
    int flippedFrom, flippedTo;
    ASSERT(MoveEncoder::decode(flippedIdx, flippedFrom, flippedTo));
    ASSERT_EQ(flippedFrom, 25);  // x=0, y=5
    ASSERT_EQ(flippedTo, 20);    // x=0, y=4
    
    // Verify double flip returns to original
    int doubleFlipped = MoveEncoder::flipVertical(flippedIdx);
    ASSERT_EQ(doubleFlipped, origIdx);
    
    // Test diagonal move (must have |dx| == |dy|)
    // From sq 0 (x=0,y=0) to sq 6 (x=1,y=1) - diagonal move
    // Flipped: sq 25 (x=0,y=5) to sq 21 (x=1,y=4)
    int diagIdx = MoveEncoder::encode(0, 6);
    ASSERT(diagIdx != MoveEncoder::INVALID_INDEX);
    
    int diagFlipped = MoveEncoder::flipVertical(diagIdx);
    ASSERT(diagFlipped != MoveEncoder::INVALID_INDEX);
    
    ASSERT(MoveEncoder::decode(diagFlipped, flippedFrom, flippedTo));
    ASSERT_EQ(flippedFrom, 25);  // x=0, y=5
    ASSERT_EQ(flippedTo, 21);    // x=1, y=4
    
    // Verify diagonal double flip
    ASSERT_EQ(MoveEncoder::flipVertical(diagFlipped), diagIdx);
}

TEST(MoveEncoder_ToFullPolicy) {
    std::vector<CompactMove> moves;
    moves.emplace_back(uint8_t(0), uint8_t(5), uint8_t(0), uint8_t(0));
    moves.emplace_back(uint8_t(1), uint8_t(6), uint8_t(0), uint8_t(0));
    
    std::vector<float> probs = {0.7f, 0.3f};
    
    auto fullPolicy = MoveEncoder::toFullPolicy(moves, probs);
    
    ASSERT_EQ(fullPolicy.size(), MoveEncoder::POLICY_SIZE);
    
    // Check the encoded positions have correct values
    int idx0 = MoveEncoder::encode(moves[0]);
    int idx1 = MoveEncoder::encode(moves[1]);
    
    ASSERT(std::abs(fullPolicy[idx0] - 0.7f) < 0.001f);
    ASSERT(std::abs(fullPolicy[idx1] - 0.3f) < 0.001f);
}

// ============================================================================
// MCTSNode tests
// ============================================================================

TEST(MCTSNode_SelectChild) {
    MCTSNode node;
    node.visitCount = 10;
    
    // Add some edges - use explicit uint8_t for CompactMove
    node.edges.emplace_back(CompactMove(uint8_t(0), uint8_t(5), uint8_t(0), uint8_t(0)), 0.5f);  // High prior
    node.edges.emplace_back(CompactMove(uint8_t(1), uint8_t(6), uint8_t(0), uint8_t(0)), 0.3f);
    node.edges.emplace_back(CompactMove(uint8_t(2), uint8_t(7), uint8_t(0), uint8_t(0)), 0.2f);
    
    // Initially, should select high-prior unvisited move
    int selected = node.selectChild(1.5f);
    ASSERT(selected >= 0 && selected < 3);
    
    // After visiting first edge, might select others
    node.edges[0].visitCount = 5;
    node.edges[0].addValue(2.5f);  // Use addValue instead of totalValue
    
    selected = node.selectChild(1.5f);
    ASSERT(selected >= 0 && selected < 3);
}

TEST(MCTSNode_VisitDistribution) {
    MCTSNode node;
    node.edges.emplace_back(CompactMove(uint8_t(0), uint8_t(5), uint8_t(0), uint8_t(0)), 0.5f);
    node.edges.emplace_back(CompactMove(uint8_t(1), uint8_t(6), uint8_t(0), uint8_t(0)), 0.3f);
    node.edges.emplace_back(CompactMove(uint8_t(2), uint8_t(7), uint8_t(0), uint8_t(0)), 0.2f);
    
    node.edges[0].visitCount = 100;
    node.edges[1].visitCount = 50;
    node.edges[2].visitCount = 50;
    
    // Low temperature - should be close to argmax
    auto dist = node.getVisitDistribution(0.001f);
    ASSERT_EQ(dist.size(), 3);
    ASSERT(dist[0] > 0.99f);  // Should be 1.0 (argmax)
    
    // Higher temperature - more uniform
    dist = node.getVisitDistribution(1.0f);
    ASSERT(dist[0] > dist[1]);  // Most visited should still be highest
    ASSERT(dist[0] < 0.99f);    // But not completely dominant
}

// ============================================================================
// MCTS integration test (with mock evaluator)
// ============================================================================

// Mock neural network that returns uniform policy and value 0
std::vector<EvalResult> mockEvaluator(
    const std::vector<const Board*>& boards,
    const std::vector<std::vector<CompactMove>>& legalMoves
) {
    std::vector<EvalResult> results;
    results.reserve(boards.size());
    
    for (size_t i = 0; i < boards.size(); ++i) {
        EvalResult res;
        res.value = 0.0f;  // Neutral evaluation
        // Uniform policy
        size_t numMoves = legalMoves[i].size();
        res.policy.resize(numMoves, 1.0f / static_cast<float>(numMoves));
        results.push_back(std::move(res));
    }
    
    return results;
}

TEST(MCTS_SearchReturnsValidPolicy) {
    MCTSConfig config;
    config.numSimulations = 50;
    config.batchSize = 8;
    config.addNoise = false;
    
    MCTS mcts(config);
    mcts.setEvalCallback(mockEvaluator);
    
    Game game(true);
    game.start();
    
    auto policy = mcts.search(game);
    
    ASSERT(!policy.empty());
    
    // Policy should sum to ~1
    float sum = 0.0f;
    for (float p : policy) {
        ASSERT(p >= 0.0f);
        sum += p;
    }
    ASSERT(std::abs(sum - 1.0f) < 0.01f);
    
    // Should have legal moves
    const auto& moves = mcts.getLegalMoves();
    ASSERT_EQ(moves.size(), policy.size());
}

TEST(MCTS_SelectMoveReturnsValidMove) {
    MCTSConfig config;
    config.numSimulations = 20;
    config.batchSize = 4;
    config.addNoise = false;
    
    MCTS mcts(config);
    mcts.setEvalCallback(mockEvaluator);
    
    Game game(true);
    game.start();
    
    mcts.search(game);
    
    CompactMove move = mcts.selectMove(1.0f);
    
    // Move should be in legal moves
    const auto& legalMoves = mcts.getLegalMoves();
    bool found = false;
    for (const auto& m : legalMoves) {
        if (m == move) {
            found = true;
            break;
        }
    }
    ASSERT(found);
}

// ============================================================================
// SelfPlayWorker test
// ============================================================================

TEST(SelfPlayWorker_PlaysGame) {
    MCTSConfig config;
    config.numSimulations = 10;  // Low for testing
    config.batchSize = 4;
    config.addNoise = false;
    config.tempDropMove = 5;
    
    SelfPlayWorker worker(config);
    worker.setEvalCallback(mockEvaluator);
    
    GameResult result = worker.playGame();
    
    ASSERT(result.numMoves > 0);
    ASSERT(!result.examples.empty());
    ASSERT(result.winner >= -1 && result.winner <= 1);
    
    // Check examples have valid data
    for (const auto& ex : result.examples) {
        ASSERT(!ex.boardPlanes.empty());
        ASSERT(!ex.policy.empty());
        ASSERT(ex.outcome >= -1.0f && ex.outcome <= 1.0f);
    }
}

// ============================================================================
// Main
// ============================================================================

int main() {
    std::cout << "=== MCTS Tests ===" << std::endl;
    
    // Initialize MoveEncoder lookup tables
    MoveEncoder::initialize();
    
    // NodePool
    RUN_TEST(NodePool_AllocateAndReset);
    RUN_TEST(NodePool_GrowsWhenFull);
    
    // MoveEncoder
    RUN_TEST(MoveEncoder_EncodeDecodeRoundTrip);
    RUN_TEST(MoveEncoder_PromotionEncoding);
    RUN_TEST(MoveEncoder_FlipVertical);
    RUN_TEST(MoveEncoder_ToFullPolicy);
    
    // MCTSNode
    RUN_TEST(MCTSNode_SelectChild);
    RUN_TEST(MCTSNode_VisitDistribution);
    
    // MCTS
    RUN_TEST(MCTS_SearchReturnsValidPolicy);
    RUN_TEST(MCTS_SelectMoveReturnsValidMove);
    
    // SelfPlayWorker
    RUN_TEST(SelfPlayWorker_PlaysGame);
    
    std::cout << std::endl;
    std::cout << "Passed: " << g_passed << std::endl;
    std::cout << "Failed: " << g_failed << std::endl;
    
    return g_failed > 0 ? 1 : 0;
}
