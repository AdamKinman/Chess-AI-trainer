#include <GameEngine/GameNode.h>
#include <algorithm>

GameNode::GameNode(Board board, bool initRules)
    : m_board(std::move(board)),
      m_rulesState(),
      m_state(GameState::NotStarted),
      m_turn(0),
      m_toMove(),
      m_parent(nullptr),
      m_children(),
      m_positionCounts(),
      m_expanded(false)
{
    if (initRules) {
        m_rulesState.initFromBoard();
    }
    // Track initial position
    m_positionCounts[m_board.hash()] = 1;
}

GameNode::GameNode(GameNode* parent, const CompactMove& move)
    : m_board(parent->m_board), // Copy parent's board
      m_rulesState(parent->m_rulesState),
      m_state(GameState::Ongoing),
      m_turn(parent->m_turn + 1),
      m_toMove(move),
      m_parent(parent),
      m_children(),
      m_positionCounts(parent->m_positionCounts), // Copy hash history
      m_expanded(false)
{
    // Apply the move to our board copy
    m_board.makeMove(move);

    // Update rules state based on move
    // En passant file
    if (move.isDoublePawn()) {
        m_rulesState.enPassantFile = static_cast<int8_t>(move.fromX());
    } else {
        m_rulesState.enPassantFile = -1;
    }

    // Update pawn start tracking
    uint8_t pieceType = m_board.pieceAt(move.to) & PIECE_TYPE_MASK;
    if (pieceType == PIECE_PAWN) {
        Color color = Board::decodePieceColor(m_board.pieceAt(move.to));
        if (color == Color::White) {
            m_rulesState.whitePawnStartFiles &= ~(1 << move.fromX());
        } else {
            m_rulesState.blackPawnStartFiles &= ~(1 << move.fromX());
        }
    }

    // Halfmove clock
    if (pieceType == PIECE_PAWN || move.isCapture()) {
        m_rulesState.halfmoveClock = 0;
    } else {
        ++m_rulesState.halfmoveClock;
    }

    // Castling rights (already updated by Board::makeMove, sync here)
    m_rulesState.castlingRights = m_board.castlingRights();

    // Track position for repetition
    uint64_t hash = m_board.hash();
    m_positionCounts[hash]++;

    // Check for threefold repetition
    if (m_positionCounts[hash] >= 3) {
        m_state = GameState::Draw;
    }

    // Check for 50-move rule
    if (m_rulesState.halfmoveClock >= 100) {
        m_state = GameState::Draw;
    }
}

GameNode* GameNode::getChild(const CompactMove& move) const {
    for (const auto& child : m_children) {
        if (child.move == move) {
            return child.node;
        }
    }
    return nullptr;
}

bool GameNode::hasChild(const CompactMove& move) const {
    for (const auto& child : m_children) {
        if (child.move == move) {
            return true;
        }
    }
    return false;
}

int GameNode::getRepetitionCount() const {
    auto it = m_positionCounts.find(m_board.hash());
    return (it != m_positionCounts.end()) ? it->second : 0;
}

void GameNode::addToHistory(uint64_t hash) {
    m_positionCounts[hash]++;
}
