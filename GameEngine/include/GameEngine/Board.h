#pragma once

#include <array>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <GameEngine/BoardConfig.h>
#include <GameEngine/CompactMove.h>
#include <GameEngine/Pieces.h>
#include <GameEngine/Util.h>

// Forward declaration
class Zobrist;

// High-performance board representation using flat array storage.
// Dimensions are fixed at compile time for maximum performance.
class Board {
public:
    // Piece list entry: tracks positions of each piece type
    static constexpr int MAX_PIECES_PER_TYPE = 10; // Max pieces of one type/color

    struct PieceList {
        std::array<uint8_t, MAX_PIECES_PER_TYPE> squares; // Square indices
        uint8_t count;

        constexpr PieceList() noexcept : squares{}, count(0) {}

        void add(uint8_t sq) noexcept {
            if (count < MAX_PIECES_PER_TYPE) {
                squares[count++] = sq;
            }
        }

        void remove(uint8_t sq) noexcept {
            for (uint8_t i = 0; i < count; ++i) {
                if (squares[i] == sq) {
                    squares[i] = squares[--count];
                    return;
                }
            }
        }

        bool contains(uint8_t sq) const noexcept {
            for (uint8_t i = 0; i < count; ++i) {
                if (squares[i] == sq) return true;
            }
            return false;
        }
    };

private:
    // Main board array: piece codes at each square
    std::array<uint8_t, BOARD_SIZE> m_squares;

    // Piece lists indexed by piece code (1-6 white, 9-14 black)
    // Index mapping: white pieces at [0-5], black pieces at [6-11]
    std::array<PieceList, 12> m_pieceLists;

    // Zobrist hash of current position
    uint64_t m_hash;

    // Game state tracked incrementally
    int8_t m_enPassantFile;      // -1 if no en passant possible
    uint8_t m_castlingRights;    // Bit 0-3: WK, WQ, BK, BQ
    uint8_t m_halfmoveClock;     // For 50-move rule
    Color m_sideToMove;

    // Helper to get piece list index from piece code
    static constexpr int pieceListIndex(uint8_t pieceCode) noexcept {
        int idx = (pieceCode & PIECE_TYPE_MASK) - 1;
        if (pieceCode & PIECE_COLOR_BIT) idx += 6;
        return idx;
    }

    void clearBoard();
    void updateHash();
    void setPieceAt(int sq, uint8_t piece);
    void removePieceAt(int sq);

public:
    Board(bool defaultStart = true);

    // Square access
    bool hasPieceAt(int x, int y) const noexcept { 
        return m_squares[toIndex(x, y)] != PIECE_NONE; 
    }
    bool hasPieceAt(int sq) const noexcept { 
        return m_squares[sq] != PIECE_NONE; 
    }
    uint8_t pieceAt(int x, int y) const noexcept { 
        return m_squares[toIndex(x, y)]; 
    }
    uint8_t pieceAt(int sq) const noexcept { 
        return m_squares[sq]; 
    }

    // Piece list access (for move generation)
    const PieceList& getPieceList(PieceType type, Color color) const noexcept {
        uint8_t code = encodePiece(type, color);
        return m_pieceLists[pieceListIndex(code)];
    }

    // Board dimensions (compile-time constants)
    static constexpr int getWidth() noexcept { return BOARD_WIDTH; }
    static constexpr int getHeight() noexcept { return BOARD_HEIGHT; }

    // State access
    uint64_t hash() const noexcept { return m_hash; }
    int8_t enPassantFile() const noexcept { return m_enPassantFile; }
    uint8_t castlingRights() const noexcept { return m_castlingRights; }
    uint8_t halfmoveClock() const noexcept { return m_halfmoveClock; }
    Color sideToMove() const noexcept { return m_sideToMove; }
    void setSideToMove(Color c) noexcept { m_sideToMove = c; }

    // Castling rights helpers
    static constexpr uint8_t CASTLE_WK = 0x01;
    static constexpr uint8_t CASTLE_WQ = 0x02;
    static constexpr uint8_t CASTLE_BK = 0x04;
    static constexpr uint8_t CASTLE_BQ = 0x08;

    bool canCastleKingside(Color c) const noexcept {
        return m_castlingRights & (c == Color::White ? CASTLE_WK : CASTLE_BK);
    }
    bool canCastleQueenside(Color c) const noexcept {
        return m_castlingRights & (c == Color::White ? CASTLE_WQ : CASTLE_BQ);
    }
    void setCastlingRights(uint8_t rights) noexcept { m_castlingRights = rights; }
    void removeCastlingRight(uint8_t right) noexcept { m_castlingRights &= ~right; }

    // Make/unmake moves (core performance-critical operations)
    UndoInfo makeMove(const CompactMove& move);
    void undoMove(const UndoInfo& undo);

    // Generate all pseudo-legal moves for the side to move
    void generateMoves(std::vector<CompactMove>& moves) const;
    void generateCaptures(std::vector<CompactMove>& moves) const;

    // Check if a square is attacked by a given color
    bool isSquareAttacked(int sq, Color byColor) const;
    bool isSquareAttacked(int x, int y, Color byColor) const {
        return isSquareAttacked(toIndex(x, y), byColor);
    }

    // Check if the king of the given color is in check
    bool isInCheck(Color color) const;

    // Position setup
    void setDefaultStartingPosition();

    // Serialization for tensor export (returns raw board data)
    std::array<uint8_t, BOARD_SIZE + 1> serializeFast() const noexcept;

    // Direct access to squares array for tensor export
    const std::array<uint8_t, BOARD_SIZE>& squares() const noexcept { return m_squares; }

    // Encode piece to piece code
    static constexpr uint8_t encodePiece(PieceType type, Color color) noexcept {
        uint8_t code = static_cast<uint8_t>(type) + 1; // 1-6
        if (color == Color::Black) code |= PIECE_COLOR_BIT;
        return code;
    }

    // Decode piece code to PieceType
    static constexpr PieceType decodePieceType(uint8_t code) noexcept {
        return static_cast<PieceType>((code & PIECE_TYPE_MASK) - 1);
    }

    // Decode piece code to Color
    static constexpr Color decodePieceColor(uint8_t code) noexcept {
        return (code & PIECE_COLOR_BIT) ? Color::Black : Color::White;
    }
};
