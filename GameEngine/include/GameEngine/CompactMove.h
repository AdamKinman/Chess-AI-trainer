#pragma once

#include <cstdint>
#include <GameEngine/BoardConfig.h>

// Compact move representation (4 bytes total)
// Encodes from-square, to-square, flags (promotion, castling, en passant, capture)
struct CompactMove {
    uint8_t from;       // Source square index (0-29 for 5x6)
    uint8_t to;         // Destination square index
    uint8_t flags;      // Move flags
    uint8_t extra;      // Promotion piece / captured piece type / rook square for castling

    // Flag bits
    static constexpr uint8_t FLAG_NONE = 0;
    static constexpr uint8_t FLAG_CAPTURE = 0x01;
    static constexpr uint8_t FLAG_PROMOTION = 0x02;
    static constexpr uint8_t FLAG_CASTLING = 0x04;
    static constexpr uint8_t FLAG_EN_PASSANT = 0x08;
    static constexpr uint8_t FLAG_DOUBLE_PAWN = 0x10;

    constexpr CompactMove() noexcept : from(0), to(0), flags(0), extra(0) {}
    
    constexpr CompactMove(uint8_t f, uint8_t t, uint8_t fl = 0, uint8_t ex = 0) noexcept
        : from(f), to(t), flags(fl), extra(ex) {}

    constexpr CompactMove(int fx, int fy, int tx, int ty, uint8_t fl = 0, uint8_t ex = 0) noexcept
        : from(static_cast<uint8_t>(toIndex(fx, fy))),
          to(static_cast<uint8_t>(toIndex(tx, ty))),
          flags(fl), extra(ex) {}

    // Convenience accessors
    constexpr int fromX() const noexcept { return from % BOARD_WIDTH; }
    constexpr int fromY() const noexcept { return from / BOARD_WIDTH; }
    constexpr int toX() const noexcept { return to % BOARD_WIDTH; }
    constexpr int toY() const noexcept { return to / BOARD_WIDTH; }

    constexpr bool isCapture() const noexcept { return flags & FLAG_CAPTURE; }
    constexpr bool isPromotion() const noexcept { return flags & FLAG_PROMOTION; }
    constexpr bool isCastling() const noexcept { return flags & FLAG_CASTLING; }
    constexpr bool isEnPassant() const noexcept { return flags & FLAG_EN_PASSANT; }
    constexpr bool isDoublePawn() const noexcept { return flags & FLAG_DOUBLE_PAWN; }

    // For promotion: extra contains the promoted piece type (PIECE_QUEEN, etc.)
    constexpr uint8_t promotionPiece() const noexcept { return extra; }
    
    // For capture: extra contains captured piece code (full code with color bit)
    constexpr uint8_t capturedPiece() const noexcept { return extra; }

    constexpr bool operator==(const CompactMove& other) const noexcept {
        return from == other.from && to == other.to && flags == other.flags && extra == other.extra;
    }

    constexpr bool operator!=(const CompactMove& other) const noexcept {
        return !(*this == other);
    }

    // Null move check
    constexpr bool isNull() const noexcept { return from == to && flags == 0; }
};

// Undo information to reverse a move
struct UndoInfo {
    CompactMove move;
    uint8_t capturedPiece;      // Piece that was captured (0 if none, includes en passant)
    uint8_t capturedSquare;     // Square where capture occurred (differs from 'to' for en passant)
    uint8_t movedPieceOriginal; // Original piece code of moved piece (for promotion undo)
    uint64_t prevHash;          // Hash before the move
    int8_t prevEnPassantFile;   // Previous en passant file (-1 if none)
    uint8_t prevCastlingRights; // Previous castling rights bitmap
    uint8_t prevHalfmoveClock;  // For 50-move rule

    UndoInfo() noexcept 
        : move(), capturedPiece(0), capturedSquare(0), movedPieceOriginal(0),
          prevHash(0), prevEnPassantFile(-1), prevCastlingRights(0), prevHalfmoveClock(0) {}
};

// Static null move for convenience
inline constexpr CompactMove NULL_MOVE{};
