#include <GameEngine/Board.h>
#include <GameEngine/Zobrist.h>

#include <algorithm>
#include <cassert>
#include <stdexcept>

void Board::clearBoard() {
    m_squares.fill(PIECE_NONE);
    for (auto& pl : m_pieceLists) {
        pl.count = 0;
    }
    m_hash = 0;
    m_enPassantFile = -1;
    m_castlingRights = 0;
    m_halfmoveClock = 0;
    m_sideToMove = Color::White;
}

void Board::updateHash() {
    const Zobrist& z = Zobrist::instance();
    m_hash = 0;
    
    for (int sq = 0; sq < BOARD_SIZE; ++sq) {
        if (m_squares[sq] != PIECE_NONE) {
            m_hash ^= z.pieceSquare(sq, m_squares[sq]);
        }
    }
    
    if (m_sideToMove == Color::Black) {
        m_hash ^= z.sideToMove();
    }
    
    for (int i = 0; i < 4; ++i) {
        if (m_castlingRights & (1 << i)) {
            m_hash ^= z.castling(i);
        }
    }
    
    if (m_enPassantFile >= 0) {
        m_hash ^= z.enPassant(m_enPassantFile);
    }
}

void Board::setPieceAt(int sq, uint8_t piece) {
    const Zobrist& z = Zobrist::instance();
    
    // Remove existing piece if any
    if (m_squares[sq] != PIECE_NONE) {
        m_hash ^= z.pieceSquare(sq, m_squares[sq]);
        m_pieceLists[pieceListIndex(m_squares[sq])].remove(static_cast<uint8_t>(sq));
    }
    
    // Add new piece
    if (piece != PIECE_NONE) {
        m_hash ^= z.pieceSquare(sq, piece);
        m_pieceLists[pieceListIndex(piece)].add(static_cast<uint8_t>(sq));
    }
    
    m_squares[sq] = piece;
}

void Board::removePieceAt(int sq) {
    setPieceAt(sq, PIECE_NONE);
}

Board::Board(bool defaultStart) {
    clearBoard();
    if (defaultStart) {
        setDefaultStartingPosition();
    }
}

void Board::setDefaultStartingPosition() {
    clearBoard();
    
    // Black pieces (row 0): Rook, King, Queen, King, Queen (two kings variant)
    setPieceAt(toIndex(0, 0), encodePiece(PieceType::rook, Color::Black));
    setPieceAt(toIndex(1, 0), encodePiece(PieceType::king, Color::Black));
    setPieceAt(toIndex(2, 0), encodePiece(PieceType::queen, Color::Black));
    setPieceAt(toIndex(3, 0), encodePiece(PieceType::king, Color::Black));
    setPieceAt(toIndex(4, 0), encodePiece(PieceType::queen, Color::Black));
    
    // Black pawns (row 1)
    for (int x = 0; x < BOARD_WIDTH; ++x) {
        setPieceAt(toIndex(x, 1), encodePiece(PieceType::pawn, Color::Black));
    }
    
    // White pawns (row 4)
    for (int x = 0; x < BOARD_WIDTH; ++x) {
        setPieceAt(toIndex(x, 4), encodePiece(PieceType::pawn, Color::White));
    }
    
    // White pieces (row 5): Rook, King, Queen, King, Queen (two kings variant)
    setPieceAt(toIndex(0, 5), encodePiece(PieceType::rook, Color::White));
    setPieceAt(toIndex(1, 5), encodePiece(PieceType::king, Color::White));
    setPieceAt(toIndex(2, 5), encodePiece(PieceType::queen, Color::White));
    setPieceAt(toIndex(3, 5), encodePiece(PieceType::king, Color::White));
    setPieceAt(toIndex(4, 5), encodePiece(PieceType::queen, Color::White));
    
    m_castlingRights = CASTLE_WK | CASTLE_WQ | CASTLE_BK | CASTLE_BQ;
    m_sideToMove = Color::White;
    updateHash();
}

UndoInfo Board::makeMove(const CompactMove& move) {
    const Zobrist& z = Zobrist::instance();
    UndoInfo undo;
    undo.move = move;
    undo.prevHash = m_hash;
    undo.prevEnPassantFile = m_enPassantFile;
    undo.prevCastlingRights = m_castlingRights;
    undo.prevHalfmoveClock = m_halfmoveClock;

    int fromSq = move.from;
    int toSq = move.to;
    uint8_t movedPiece = m_squares[fromSq];
    undo.movedPieceOriginal = movedPiece;

    // Handle castling specially - no piece is captured, we're swapping king and rook
    if (move.isCastling()) {
        undo.capturedPiece = PIECE_NONE;
        undo.capturedSquare = static_cast<uint8_t>(toSq);

        int rookFromSq = move.extra; // Rook's original square
        uint8_t rook = m_squares[rookFromSq];
        int rookToSq;
        if (move.toX() > move.fromX()) {
            rookToSq = toIndex(move.toX() - 1, move.toY());
        } else {
            rookToSq = toIndex(move.toX() + 1, move.toY());
        }

        // Remove both pieces
        removePieceAt(fromSq);    // King
        removePieceAt(rookFromSq); // Rook
        // Place both pieces in new positions
        setPieceAt(toSq, movedPiece);  // King to rook's square
        setPieceAt(rookToSq, rook);    // Rook to king's square (or adjacent)
    }
    // Handle en passant capture
    else if (move.isEnPassant()) {
        int capturedSq = toIndex(move.toX(), move.fromY());
        undo.capturedPiece = m_squares[capturedSq];
        undo.capturedSquare = static_cast<uint8_t>(capturedSq);
        removePieceAt(capturedSq);
        removePieceAt(fromSq);

        uint8_t placedPiece = movedPiece;
        if (move.isPromotion()) {
            Color color = decodePieceColor(movedPiece);
            placedPiece = encodePiece(static_cast<PieceType>(move.promotionPiece() - 1), color);
        }
        setPieceAt(toSq, placedPiece);
    }
    // Normal moves (including captures and promotions)
    else {
        undo.capturedPiece = m_squares[toSq];
        undo.capturedSquare = static_cast<uint8_t>(toSq);

        removePieceAt(fromSq);

        uint8_t placedPiece = movedPiece;
        if (move.isPromotion()) {
            Color color = decodePieceColor(movedPiece);
            placedPiece = encodePiece(static_cast<PieceType>(move.promotionPiece() - 1), color);
        }

        if (m_squares[toSq] != PIECE_NONE) {
            removePieceAt(toSq);
        }
        setPieceAt(toSq, placedPiece);
    }

    // Update castling rights
    uint8_t pieceType = movedPiece & PIECE_TYPE_MASK;
    if (pieceType == PIECE_KING) {
        if (decodePieceColor(movedPiece) == Color::White) {
            if (m_castlingRights & (CASTLE_WK | CASTLE_WQ)) {
                m_hash ^= z.castling(0) * ((m_castlingRights & CASTLE_WK) ? 1 : 0);
                m_hash ^= z.castling(1) * ((m_castlingRights & CASTLE_WQ) ? 1 : 0);
                m_castlingRights &= ~(CASTLE_WK | CASTLE_WQ);
            }
        } else {
            if (m_castlingRights & (CASTLE_BK | CASTLE_BQ)) {
                m_hash ^= z.castling(2) * ((m_castlingRights & CASTLE_BK) ? 1 : 0);
                m_hash ^= z.castling(3) * ((m_castlingRights & CASTLE_BQ) ? 1 : 0);
                m_castlingRights &= ~(CASTLE_BK | CASTLE_BQ);
            }
        }
    } else if (pieceType == PIECE_ROOK) {
        // Rook moved from corner
        if (fromSq == toIndex(0, BOARD_HEIGHT - 1) && (m_castlingRights & CASTLE_WQ)) {
            m_hash ^= z.castling(1);
            m_castlingRights &= ~CASTLE_WQ;
        } else if (fromSq == toIndex(BOARD_WIDTH - 1, BOARD_HEIGHT - 1) && (m_castlingRights & CASTLE_WK)) {
            m_hash ^= z.castling(0);
            m_castlingRights &= ~CASTLE_WK;
        } else if (fromSq == toIndex(0, 0) && (m_castlingRights & CASTLE_BQ)) {
            m_hash ^= z.castling(3);
            m_castlingRights &= ~CASTLE_BQ;
        } else if (fromSq == toIndex(BOARD_WIDTH - 1, 0) && (m_castlingRights & CASTLE_BK)) {
            m_hash ^= z.castling(2);
            m_castlingRights &= ~CASTLE_BK;
        }
    }

    // Rook captured on corner
    if (undo.capturedPiece != PIECE_NONE && (undo.capturedPiece & PIECE_TYPE_MASK) == PIECE_ROOK) {
        if (toSq == toIndex(0, BOARD_HEIGHT - 1) && (m_castlingRights & CASTLE_WQ)) {
            m_hash ^= z.castling(1);
            m_castlingRights &= ~CASTLE_WQ;
        } else if (toSq == toIndex(BOARD_WIDTH - 1, BOARD_HEIGHT - 1) && (m_castlingRights & CASTLE_WK)) {
            m_hash ^= z.castling(0);
            m_castlingRights &= ~CASTLE_WK;
        } else if (toSq == toIndex(0, 0) && (m_castlingRights & CASTLE_BQ)) {
            m_hash ^= z.castling(3);
            m_castlingRights &= ~CASTLE_BQ;
        } else if (toSq == toIndex(BOARD_WIDTH - 1, 0) && (m_castlingRights & CASTLE_BK)) {
            m_hash ^= z.castling(2);
            m_castlingRights &= ~CASTLE_BK;
        }
    }

    // Update en passant
    if (m_enPassantFile >= 0) {
        m_hash ^= z.enPassant(m_enPassantFile);
    }
    if (move.isDoublePawn()) {
        m_enPassantFile = static_cast<int8_t>(move.fromX());
        m_hash ^= z.enPassant(m_enPassantFile);
    } else {
        m_enPassantFile = -1;
    }

    // Update halfmove clock
    if (pieceType == PIECE_PAWN || undo.capturedPiece != PIECE_NONE) {
        m_halfmoveClock = 0;
    } else {
        ++m_halfmoveClock;
    }

    // Flip side to move
    m_sideToMove = (m_sideToMove == Color::White) ? Color::Black : Color::White;
    m_hash ^= z.sideToMove();

    return undo;
}

void Board::undoMove(const UndoInfo& undo) {
    const CompactMove& move = undo.move;
    int fromSq = move.from;
    int toSq = move.to;

    // Restore piece to source square
    removePieceAt(toSq);
    setPieceAt(fromSq, undo.movedPieceOriginal);

    // Restore captured piece
    if (undo.capturedPiece != PIECE_NONE) {
        setPieceAt(undo.capturedSquare, undo.capturedPiece);
    }

    // Undo castling - move rook back
    if (move.isCastling()) {
        int rookFromSq = move.extra;
        int rookToSq;
        if (move.toX() > move.fromX()) {
            rookToSq = toIndex(move.toX() - 1, move.toY());
        } else {
            rookToSq = toIndex(move.toX() + 1, move.toY());
        }
        uint8_t rook = m_squares[rookToSq];
        removePieceAt(rookToSq);
        setPieceAt(rookFromSq, rook);
    }

    // Restore state
    m_hash = undo.prevHash;
    m_enPassantFile = undo.prevEnPassantFile;
    m_castlingRights = undo.prevCastlingRights;
    m_halfmoveClock = undo.prevHalfmoveClock;
    m_sideToMove = (m_sideToMove == Color::White) ? Color::Black : Color::White;
}

bool Board::isSquareAttacked(int sq, Color byColor) const {
    int x = sq % BOARD_WIDTH;
    int y = sq / BOARD_WIDTH;
    uint8_t colorBit = (byColor == Color::Black) ? PIECE_COLOR_BIT : 0;

    // Check for pawn attacks
    int pawnDir = (byColor == Color::White) ? 1 : -1;
    int pawnY = y + pawnDir;
    if (pawnY >= 0 && pawnY < BOARD_HEIGHT) {
        if (x > 0) {
            uint8_t p = m_squares[toIndex(x - 1, pawnY)];
            if (p == (PIECE_PAWN | colorBit)) return true;
        }
        if (x < BOARD_WIDTH - 1) {
            uint8_t p = m_squares[toIndex(x + 1, pawnY)];
            if (p == (PIECE_PAWN | colorBit)) return true;
        }
    }

    // Check for knight attacks
    static constexpr int knightMoves[8][2] = {
        {-2, -1}, {-2, 1}, {-1, -2}, {-1, 2},
        {1, -2}, {1, 2}, {2, -1}, {2, 1}
    };
    for (const auto& km : knightMoves) {
        int nx = x + km[0];
        int ny = y + km[1];
        if (inBounds(nx, ny)) {
            uint8_t p = m_squares[toIndex(nx, ny)];
            if (p == (PIECE_KNIGHT | colorBit)) return true;
        }
    }

    // Check for king attacks
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = x + dx;
            int ny = y + dy;
            if (inBounds(nx, ny)) {
                uint8_t p = m_squares[toIndex(nx, ny)];
                if (p == (PIECE_KING | colorBit)) return true;
            }
        }
    }

    // Check sliding pieces (rook/queen for straight, bishop/queen for diagonal)
    static constexpr int directions[8][2] = {
        {0, 1}, {0, -1}, {1, 0}, {-1, 0},  // Rook/Queen
        {1, 1}, {1, -1}, {-1, 1}, {-1, -1} // Bishop/Queen
    };

    for (int d = 0; d < 8; ++d) {
        int dx = directions[d][0];
        int dy = directions[d][1];
        int nx = x + dx;
        int ny = y + dy;

        while (inBounds(nx, ny)) {
            uint8_t p = m_squares[toIndex(nx, ny)];
            if (p != PIECE_NONE) {
                if ((p & PIECE_COLOR_BIT) == colorBit) {
                    uint8_t type = p & PIECE_TYPE_MASK;
                    if (d < 4) {
                        // Straight direction
                        if (type == PIECE_ROOK || type == PIECE_QUEEN) return true;
                    } else {
                        // Diagonal direction
                        if (type == PIECE_BISHOP || type == PIECE_QUEEN) return true;
                    }
                }
                break;
            }
            nx += dx;
            ny += dy;
        }
    }

    return false;
}

bool Board::isInCheck(Color color) const {
    // Find king(s) of the given color
    uint8_t kingCode = encodePiece(PieceType::king, color);
    const PieceList& kings = m_pieceLists[pieceListIndex(kingCode)];
    Color opponent = (color == Color::White) ? Color::Black : Color::White;

    for (uint8_t i = 0; i < kings.count; ++i) {
        if (isSquareAttacked(kings.squares[i], opponent)) {
            return true;
        }
    }
    return false;
}

void Board::generateMoves(std::vector<CompactMove>& moves) const {
    moves.clear();
    moves.reserve(64); // Typical max moves

    Color color = m_sideToMove;
    uint8_t colorBit = (color == Color::Black) ? PIECE_COLOR_BIT : 0;
    uint8_t oppColorBit = (color == Color::White) ? PIECE_COLOR_BIT : 0;
    int pawnDir = (color == Color::White) ? -1 : 1;
    int promotionRow = (color == Color::White) ? 0 : BOARD_HEIGHT - 1;
    int startRow = (color == Color::White) ? BOARD_HEIGHT - 2 : 1;

    // Iterate through piece lists
    for (int pt = 0; pt < 6; ++pt) {
        int listIdx = pt + (color == Color::Black ? 6 : 0);
        const PieceList& pl = m_pieceLists[listIdx];
        PieceType pieceType = static_cast<PieceType>(pt);

        for (uint8_t i = 0; i < pl.count; ++i) {
            int fromSq = pl.squares[i];
            int fx = fromSq % BOARD_WIDTH;
            int fy = fromSq / BOARD_WIDTH;

            switch (pieceType) {
                case PieceType::pawn: {
                    // Forward move
                    int ty = fy + pawnDir;
                    if (ty >= 0 && ty < BOARD_HEIGHT && !hasPieceAt(fx, ty)) {
                        if (ty == promotionRow) {
                            // Promotion - only to queen (simplified variant)
                            moves.emplace_back(fx, fy, fx, ty, CompactMove::FLAG_PROMOTION, PIECE_QUEEN);
                        } else {
                            moves.emplace_back(fx, fy, fx, ty);
                        }

                        // Double move from start
                        if (fy == startRow) {
                            int ty2 = fy + 2 * pawnDir;
                            if (!hasPieceAt(fx, ty2)) {
                                moves.emplace_back(fx, fy, fx, ty2, CompactMove::FLAG_DOUBLE_PAWN);
                            }
                        }
                    }

                    // Captures
                    for (int dx = -1; dx <= 1; dx += 2) {
                        int tx = fx + dx;
                        if (tx >= 0 && tx < BOARD_WIDTH && ty >= 0 && ty < BOARD_HEIGHT) {
                            uint8_t target = pieceAt(tx, ty);
                            if (target != PIECE_NONE && (target & PIECE_COLOR_BIT) == oppColorBit) {
                                if (ty == promotionRow) {
                                    // Capture with promotion - only to queen (simplified variant)
                                    moves.emplace_back(fx, fy, tx, ty,
                                        CompactMove::FLAG_CAPTURE | CompactMove::FLAG_PROMOTION, PIECE_QUEEN);
                                } else {
                                    moves.emplace_back(fx, fy, tx, ty, CompactMove::FLAG_CAPTURE, target);
                                }
                            }
                            // En passant
                            else if (m_enPassantFile == tx && ty == (color == Color::White ? 2 : BOARD_HEIGHT - 3)) {
                                moves.emplace_back(fx, fy, tx, ty, CompactMove::FLAG_EN_PASSANT | CompactMove::FLAG_CAPTURE);
                            }
                        }
                    }
                    break;
                }

                case PieceType::knight: {
                    static constexpr int knightMoves[8][2] = {
                        {-2, -1}, {-2, 1}, {-1, -2}, {-1, 2},
                        {1, -2}, {1, 2}, {2, -1}, {2, 1}
                    };
                    for (const auto& km : knightMoves) {
                        int tx = fx + km[0];
                        int ty = fy + km[1];
                        if (inBounds(tx, ty)) {
                            uint8_t target = pieceAt(tx, ty);
                            if (target == PIECE_NONE) {
                                moves.emplace_back(fx, fy, tx, ty);
                            } else if ((target & PIECE_COLOR_BIT) == oppColorBit) {
                                moves.emplace_back(fx, fy, tx, ty, CompactMove::FLAG_CAPTURE, target);
                            }
                        }
                    }
                    break;
                }

                case PieceType::king: {
                    for (int dx = -1; dx <= 1; ++dx) {
                        for (int dy = -1; dy <= 1; ++dy) {
                            if (dx == 0 && dy == 0) continue;
                            int tx = fx + dx;
                            int ty = fy + dy;
                            if (inBounds(tx, ty)) {
                                uint8_t target = pieceAt(tx, ty);
                                if (target == PIECE_NONE) {
                                    moves.emplace_back(fx, fy, tx, ty);
                                } else if ((target & PIECE_COLOR_BIT) == oppColorBit) {
                                    moves.emplace_back(fx, fy, tx, ty, CompactMove::FLAG_CAPTURE, target);
                                }
                            }
                        }
                    }
                    // Castling is handled separately
                    break;
                }

                case PieceType::rook:
                case PieceType::bishop:
                case PieceType::queen: {
                    static constexpr int rookDirs[4][2] = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}};
                    static constexpr int bishopDirs[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};

                    const int (*dirs)[2] = nullptr;
                    int numDirs = 0;
                    
                    if (pieceType == PieceType::rook) {
                        dirs = rookDirs;
                        numDirs = 4;
                    } else if (pieceType == PieceType::bishop) {
                        dirs = bishopDirs;
                        numDirs = 4;
                    } else { // Queen
                        // Queen uses both
                        for (int d = 0; d < 4; ++d) {
                            int dx = rookDirs[d][0];
                            int dy = rookDirs[d][1];
                            int tx = fx + dx, ty = fy + dy;
                            while (inBounds(tx, ty)) {
                                uint8_t target = pieceAt(tx, ty);
                                if (target == PIECE_NONE) {
                                    moves.emplace_back(fx, fy, tx, ty);
                                } else {
                                    if ((target & PIECE_COLOR_BIT) == oppColorBit) {
                                        moves.emplace_back(fx, fy, tx, ty, CompactMove::FLAG_CAPTURE, target);
                                    }
                                    break;
                                }
                                tx += dx;
                                ty += dy;
                            }
                        }
                        dirs = bishopDirs;
                        numDirs = 4;
                    }

                    for (int d = 0; d < numDirs; ++d) {
                        int dx = dirs[d][0];
                        int dy = dirs[d][1];
                        int tx = fx + dx, ty = fy + dy;
                        while (inBounds(tx, ty)) {
                            uint8_t target = pieceAt(tx, ty);
                            if (target == PIECE_NONE) {
                                moves.emplace_back(fx, fy, tx, ty);
                            } else {
                                if ((target & PIECE_COLOR_BIT) == oppColorBit) {
                                    moves.emplace_back(fx, fy, tx, ty, CompactMove::FLAG_CAPTURE, target);
                                }
                                break;
                            }
                            tx += dx;
                            ty += dy;
                        }
                    }
                    break;
                }
            }
        }
    }

    // Castling - custom logic for this variant
    // King can castle by moving onto a rook's square on the same row
    // The rook then moves to where the king was
    uint8_t kingCode = encodePiece(PieceType::king, color);
    const PieceList& kings = m_pieceLists[pieceListIndex(kingCode)];
    uint8_t rookCode = encodePiece(PieceType::rook, color);
    const PieceList& rooks = m_pieceLists[pieceListIndex(rookCode)];

    for (uint8_t ki = 0; ki < kings.count; ++ki) {
        int kingSq = kings.squares[ki];
        int kx = kingSq % BOARD_WIDTH;
        int ky = kingSq / BOARD_WIDTH;

        // Check if this king still has castling rights
        bool canCastle = false;
        if (color == Color::White) {
            // White king at column 1 can castle queenside with rook at 0
            // White king at column 3 can castle kingside with rook at 4
            if (kx == 1 && (m_castlingRights & CASTLE_WQ)) canCastle = true;
            if (kx == 3 && (m_castlingRights & CASTLE_WK)) canCastle = true;
        } else {
            if (kx == 1 && (m_castlingRights & CASTLE_BQ)) canCastle = true;
            if (kx == 3 && (m_castlingRights & CASTLE_BK)) canCastle = true;
        }

        if (!canCastle) continue;

        for (uint8_t ri = 0; ri < rooks.count; ++ri) {
            int rookSq = rooks.squares[ri];
            int rx = rookSq % BOARD_WIDTH;
            int ry = rookSq / BOARD_WIDTH;

            // Must be on same row
            if (ry != ky) continue;

            // Check all squares between king and rook are empty
            int direction = (rx < kx) ? -1 : 1;
            bool pathClear = true;
            for (int x = kx + direction; x != rx; x += direction) {
                if (hasPieceAt(x, ky)) {
                    pathClear = false;
                    break;
                }
            }
            if (!pathClear) continue;

            // Check that we have the correct castling right for this rook
            bool hasRight = false;
            if (color == Color::White) {
                if (direction < 0 && (m_castlingRights & CASTLE_WQ)) hasRight = true;
                if (direction > 0 && (m_castlingRights & CASTLE_WK)) hasRight = true;
            } else {
                if (direction < 0 && (m_castlingRights & CASTLE_BQ)) hasRight = true;
                if (direction > 0 && (m_castlingRights & CASTLE_BK)) hasRight = true;
            }
            if (!hasRight) continue;

            // Generate castling move: king moves to rook's square
            // Store rook's original square in 'extra' for undoing
            moves.emplace_back(
                static_cast<uint8_t>(kx), static_cast<uint8_t>(ky),
                static_cast<uint8_t>(rx), static_cast<uint8_t>(ry),
                CompactMove::FLAG_CASTLING,
                static_cast<uint8_t>(rookSq)
            );
        }
    }
}

void Board::generateCaptures(std::vector<CompactMove>& moves) const {
    moves.clear();
    moves.reserve(32);
    
    // Similar to generateMoves but only captures
    // This is used for quiescence search
    std::vector<CompactMove> allMoves;
    generateMoves(allMoves);
    
    for (const auto& m : allMoves) {
        if (m.isCapture()) {
            moves.push_back(m);
        }
    }
}

std::array<uint8_t, BOARD_SIZE + 1> Board::serializeFast() const noexcept {
    std::array<uint8_t, BOARD_SIZE + 1> data;
    data[0] = (m_sideToMove == Color::White) ? 1 : 0;
    for (int i = 0; i < BOARD_SIZE; ++i) {
        data[i + 1] = m_squares[i];
    }
    return data;
}
