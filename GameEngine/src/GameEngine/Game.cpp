#include <GameEngine/Game.h>
#include <stdexcept>
#include <algorithm>

Game::Game(bool defaultStart)
    : m_rootNode(std::make_unique<GameNode>(Board(defaultStart), true)),
      m_currentNode(m_rootNode.get())
{
}

Game::Game(Board board)
    : m_rootNode(std::make_unique<GameNode>(std::move(board), true)),
      m_currentNode(m_rootNode.get())
{
}

void Game::start() {
    if (getGameState() != GameState::NotStarted) {
        throw std::runtime_error("Game already started");
    }
    m_currentNode->setState(GameState::Ongoing);
}

GameState Game::getGameState() const noexcept {
    return m_currentNode->getState();
}

int Game::getTurn() const noexcept {
    return m_currentNode->getTurn();
}

Color Game::getTurnColor() const noexcept {
    return m_currentNode->getTurnColor();
}

const Board& Game::getBoard() const noexcept {
    return m_currentNode->getBoard();
}

uint64_t Game::getHash() const noexcept {
    return m_currentNode->getHash();
}

bool Game::isValidMove(const CompactMove& move) {
    if (!isExpanded()) {
        expand();
    }
    return m_currentNode->hasChild(move);
}

bool Game::isValidMove(int fx, int fy, int tx, int ty) {
    if (!isExpanded()) {
        expand();
    }
    uint8_t from = static_cast<uint8_t>(toIndex(fx, fy));
    uint8_t to = static_cast<uint8_t>(toIndex(tx, ty));

    for (const auto& child : m_currentNode->getChildren()) {
        if (child.move.from == from && child.move.to == to) {
            return true;
        }
    }
    return false;
}

void Game::playMove(const CompactMove& move) {
    if (getGameState() != GameState::Ongoing) {
        throw std::runtime_error("Cannot play move: game not ongoing");
    }

    if (!isExpanded()) {
        expand();
    }

    // Find the child node for this move
    for (auto& child : m_currentNode->getChildrenMut()) {
        if (child.move == move) {
            if (!child.node) {
                // Create node on demand
                child.node = createChildNode(m_currentNode, move);
            }
            m_currentNode = child.node;
            return;
        }
    }

    throw std::invalid_argument("Invalid move");
}

void Game::playMove(int fx, int fy, int tx, int ty) {
    if (getGameState() != GameState::Ongoing) {
        throw std::runtime_error("Cannot play move: game not ongoing");
    }

    if (!isExpanded()) {
        expand();
    }

    uint8_t from = static_cast<uint8_t>(toIndex(fx, fy));
    uint8_t to = static_cast<uint8_t>(toIndex(tx, ty));

    for (auto& child : m_currentNode->getChildrenMut()) {
        if (child.move.from == from && child.move.to == to) {
            if (!child.node) {
                child.node = createChildNode(m_currentNode, child.move);
            }
            m_currentNode = child.node;
            return;
        }
    }

    throw std::invalid_argument("Invalid move");
}

void Game::undoLastMove() {
    if (!m_currentNode->hasParent()) {
        throw std::runtime_error("Cannot undo: no parent node");
    }
    m_currentNode = m_currentNode->getParent();
}

bool Game::isInCheck(Color color) const {
    return m_currentNode->getBoard().isInCheck(color);
}

bool Game::isInCheck() const {
    return isInCheck(getTurnColor());
}

bool Game::hasPieceAt(int x, int y) const {
    return m_currentNode->getBoard().hasPieceAt(x, y);
}

uint8_t Game::getPieceCodeAt(int x, int y) const {
    return m_currentNode->getBoard().pieceAt(x, y);
}

bool Game::isExpanded() const noexcept {
    return m_currentNode->isExpanded();
}

void Game::expand() {
    if (m_currentNode->isExpanded()) {
        return;
    }

    if (getGameState() != GameState::Ongoing) {
        m_currentNode->setExpanded(true);
        return;
    }

    // Generate all pseudo-legal moves
    std::vector<CompactMove> moves;
    generateLegalMoves(moves);

    // Add children (nodes created lazily on demand)
    for (const auto& move : moves) {
        m_currentNode->addChild(move, nullptr);
    }

    m_currentNode->setExpanded(true);

    // Update game state based on available moves
    updateGameState();
}

const std::vector<ChildNode>& Game::getLegalMoves() const {
    return m_currentNode->getChildren();
}

std::vector<CompactMove> Game::getLegalMoveList() const {
    std::vector<CompactMove> result;
    result.reserve(m_currentNode->getChildren().size());
    for (const auto& child : m_currentNode->getChildren()) {
        result.push_back(child.move);
    }
    return result;
}

void Game::setCurrentNode(GameNode* node) {
    m_currentNode = node;
}

void Game::makeRoot() {
    m_currentNode->removeParent();
}

void Game::releaseUnusedNodes() {
    // Clear pool of unused nodes
    m_nodePool.clear();
}

GameNode* Game::createChildNode(GameNode* parent, const CompactMove& move) {
    auto node = std::make_unique<GameNode>(parent, move);
    GameNode* ptr = node.get();
    m_nodePool.push_back(std::move(node));
    return ptr;
}

void Game::generateLegalMoves(std::vector<CompactMove>& moves) const {
    const Board& board = m_currentNode->getBoard();
    const RulesState& rules = m_currentNode->getRulesState();
    Color color = board.sideToMove();

    // Get pseudo-legal moves from board
    std::vector<CompactMove> pseudoLegal;
    board.generateMoves(pseudoLegal);

    // Add castling moves
    if (color == Color::White) {
        // Kingside castling (assuming king at index 1, rook could be at various positions)
        // This variant has unusual piece placement, so we check based on actual positions
        const auto& kings = board.getPieceList(PieceType::king, Color::White);
        const auto& rooks = board.getPieceList(PieceType::rook, Color::White);

        for (uint8_t ki = 0; ki < kings.count; ++ki) {
            int kingX = kings.squares[ki] % BOARD_WIDTH;
            int kingY = kings.squares[ki] / BOARD_WIDTH;

            for (uint8_t ri = 0; ri < rooks.count; ++ri) {
                int rookX = rooks.squares[ri] % BOARD_WIDTH;
                int rookY = rooks.squares[ri] / BOARD_WIDTH;

                if (rookY != kingY) continue; // Same row

                // Check if castling is still allowed and path is clear
                bool canCastle = true;
                int dir = (rookX > kingX) ? 1 : -1;
                int kingDest = kingX + 2 * dir;

                // Check squares between king and destination
                for (int x = kingX + dir; x != rookX && canCastle; x += dir) {
                    if (board.hasPieceAt(x, kingY)) {
                        canCastle = false;
                    }
                }

                // Check king doesn't pass through check
                if (canCastle) {
                    Color opponent = Color::Black;
                    for (int x = kingX; x != kingDest + dir && canCastle; x += dir) {
                        if (board.isSquareAttacked(x, kingY, opponent)) {
                            canCastle = false;
                        }
                    }
                }

                if (canCastle && inBounds(kingDest, kingY)) {
                    CompactMove castleMove(
                        static_cast<uint8_t>(kings.squares[ki]),
                        static_cast<uint8_t>(toIndex(kingDest, kingY)),
                        CompactMove::FLAG_CASTLING,
                        static_cast<uint8_t>(rooks.squares[ri])
                    );
                    pseudoLegal.push_back(castleMove);
                }
            }
        }
    } else {
        // Black castling (similar logic)
        const auto& kings = board.getPieceList(PieceType::king, Color::Black);
        const auto& rooks = board.getPieceList(PieceType::rook, Color::Black);

        for (uint8_t ki = 0; ki < kings.count; ++ki) {
            int kingX = kings.squares[ki] % BOARD_WIDTH;
            int kingY = kings.squares[ki] / BOARD_WIDTH;

            for (uint8_t ri = 0; ri < rooks.count; ++ri) {
                int rookX = rooks.squares[ri] % BOARD_WIDTH;
                int rookY = rooks.squares[ri] / BOARD_WIDTH;

                if (rookY != kingY) continue;

                bool canCastle = true;
                int dir = (rookX > kingX) ? 1 : -1;
                int kingDest = kingX + 2 * dir;

                for (int x = kingX + dir; x != rookX && canCastle; x += dir) {
                    if (board.hasPieceAt(x, kingY)) {
                        canCastle = false;
                    }
                }

                if (canCastle) {
                    Color opponent = Color::White;
                    for (int x = kingX; x != kingDest + dir && canCastle; x += dir) {
                        if (board.isSquareAttacked(x, kingY, opponent)) {
                            canCastle = false;
                        }
                    }
                }

                if (canCastle && inBounds(kingDest, kingY)) {
                    CompactMove castleMove(
                        static_cast<uint8_t>(kings.squares[ki]),
                        static_cast<uint8_t>(toIndex(kingDest, kingY)),
                        CompactMove::FLAG_CASTLING,
                        static_cast<uint8_t>(rooks.squares[ri])
                    );
                    pseudoLegal.push_back(castleMove);
                }
            }
        }
    }

    // Filter to only legal moves (don't leave king in check)
    moves.clear();
    moves.reserve(pseudoLegal.size());

    for (const auto& move : pseudoLegal) {
        if (!leavesKingInCheck(move)) {
            moves.push_back(move);
        }
    }
}

bool Game::leavesKingInCheck(const CompactMove& move) const {
    // Make the move on a copy, check if king is in check
    Board testBoard = m_currentNode->getBoard();
    testBoard.makeMove(move);
    Color color = m_currentNode->getTurnColor();
    return testBoard.isInCheck(color);
}

void Game::updateGameState() {
    if (m_currentNode->getChildren().empty()) {
        // No legal moves
        if (isInCheck()) {
            // Checkmate
            Color loser = getTurnColor();
            m_currentNode->setState(loser == Color::White ? GameState::BlackVictory : GameState::WhiteVictory);
        } else {
            // Stalemate
            m_currentNode->setState(GameState::Draw);
        }
    }
}
