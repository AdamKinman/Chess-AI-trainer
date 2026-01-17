#pragma once

#include <cstdint>
#include <array>
#include <GameEngine/BoardConfig.h>

// Zobrist hashing for fast position comparison and repetition detection.
// Pre-computed random numbers for each (square, piece) combination.

class Zobrist {
public:
    // Get the singleton instance (lazy initialization with random values)
    static const Zobrist& instance();

    // Get hash component for a piece at a square
    // pieceCode: encoded piece (1-6 for white, 9-14 for black, 0 = empty)
    uint64_t pieceSquare(int square, uint8_t pieceCode) const noexcept {
        if (pieceCode == PIECE_NONE) return 0;
        // Map piece code to index: white 1-6 -> 0-5, black 9-14 -> 6-11
        int pieceIndex = (pieceCode & PIECE_TYPE_MASK) - 1;
        if (pieceCode & PIECE_COLOR_BIT) pieceIndex += 6;
        return m_pieceSquare[square][pieceIndex];
    }

    uint64_t pieceSquare(int x, int y, uint8_t pieceCode) const noexcept {
        return pieceSquare(toIndex(x, y), pieceCode);
    }

    // Hash component for side to move (XOR when black to move)
    uint64_t sideToMove() const noexcept { return m_sideToMove; }

    // Hash components for castling rights (indexed 0-3 for each right)
    uint64_t castling(int index) const noexcept { return m_castling[index]; }

    // Hash component for en passant file (0-7, or use 8 for "no ep")
    uint64_t enPassant(int file) const noexcept { 
        return (file >= 0 && file < BOARD_WIDTH) ? m_enPassant[file] : 0; 
    }

private:
    Zobrist();

    // 12 piece types (6 white + 6 black) per square
    std::array<std::array<uint64_t, 12>, BOARD_SIZE> m_pieceSquare;
    uint64_t m_sideToMove;
    std::array<uint64_t, 4> m_castling;
    std::array<uint64_t, BOARD_WIDTH> m_enPassant;
};
