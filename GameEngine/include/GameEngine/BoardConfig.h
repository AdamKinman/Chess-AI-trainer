#pragma once

#include <cstdint>

// Static board dimensions - change these to adjust board size at compile time.
// Using constexpr allows the compiler to optimize all board operations.
inline constexpr int BOARD_WIDTH = 5;
inline constexpr int BOARD_HEIGHT = 6;
inline constexpr int BOARD_SIZE = BOARD_WIDTH * BOARD_HEIGHT;

// Convert 2D coordinates to flat index
inline constexpr int toIndex(int x, int y) noexcept {
    return y * BOARD_WIDTH + x;
}

// Check if coordinates are within bounds
inline constexpr bool inBounds(int x, int y) noexcept {
    return x >= 0 && x < BOARD_WIDTH && y >= 0 && y < BOARD_HEIGHT;
}

// Piece encoding for flat array storage:
// 0 = empty
// 1-6 = White pieces (king, queen, rook, bishop, knight, pawn)
// 9-14 = Black pieces (king, queen, rook, bishop, knight, pawn)
// Bit 3 (0x08) indicates black
inline constexpr uint8_t PIECE_NONE = 0;
inline constexpr uint8_t PIECE_COLOR_BIT = 0x08;
inline constexpr uint8_t PIECE_TYPE_MASK = 0x07;

// Piece type values (1-6)
inline constexpr uint8_t PIECE_KING = 1;
inline constexpr uint8_t PIECE_QUEEN = 2;
inline constexpr uint8_t PIECE_ROOK = 3;
inline constexpr uint8_t PIECE_BISHOP = 4;
inline constexpr uint8_t PIECE_KNIGHT = 5;
inline constexpr uint8_t PIECE_PAWN = 6;
