#pragma once

#include <array>
#include <cstdint>
#include <GameEngine/BoardConfig.h>
#include <GameEngine/CompactMove.h>

// POD state for all special rules - replaces polymorphic SpecialRuleHandler clones.
// This is incrementally updated via makeMove/undoMove for maximum performance.
struct RulesState {
    // Castling: bitfield indicating which castling options are still available
    // Bit layout matches Board::CASTLE_* constants
    uint8_t castlingRights;

    // En passant: file (0-4) of pawn that just moved two squares, or -1 if none
    int8_t enPassantFile;

    // Fifty-move rule: half-moves since last capture or pawn move
    uint8_t halfmoveClock;

    // Pawn start positions tracking (for double move rule)
    // Bitfield: bit i set if pawn at file i on starting rank can still double-move
    uint8_t whitePawnStartFiles;
    uint8_t blackPawnStartFiles;

    constexpr RulesState() noexcept
        : castlingRights(0x0F), // All castling initially available
          enPassantFile(-1),
          halfmoveClock(0),
          whitePawnStartFiles(0x1F), // All 5 files
          blackPawnStartFiles(0x1F)
    {}

    // Initialize from board's starting position
    void initFromBoard() {
        castlingRights = 0x0F;
        enPassantFile = -1;
        halfmoveClock = 0;
        whitePawnStartFiles = 0x1F;
        blackPawnStartFiles = 0x1F;
    }
};

// Undo information for rules state
struct RulesStateUndo {
    uint8_t prevCastlingRights;
    int8_t prevEnPassantFile;
    uint8_t prevHalfmoveClock;
    uint8_t prevWhitePawnStartFiles;
    uint8_t prevBlackPawnStartFiles;

    constexpr RulesStateUndo() noexcept = default;

    explicit RulesStateUndo(const RulesState& rs) noexcept
        : prevCastlingRights(rs.castlingRights),
          prevEnPassantFile(rs.enPassantFile),
          prevHalfmoveClock(rs.halfmoveClock),
          prevWhitePawnStartFiles(rs.whitePawnStartFiles),
          prevBlackPawnStartFiles(rs.blackPawnStartFiles)
    {}
};

// Castling option descriptor
struct CastlingOption {
    uint8_t kingFrom;    // King's starting square
    uint8_t kingTo;      // King's destination square
    uint8_t rookFrom;    // Rook's starting square
    uint8_t rookTo;      // Rook's destination square
    uint8_t rightBit;    // Which castling right bit this option uses

    constexpr CastlingOption() noexcept
        : kingFrom(0), kingTo(0), rookFrom(0), rookTo(0), rightBit(0) {}

    constexpr CastlingOption(uint8_t kf, uint8_t kt, uint8_t rf, uint8_t rt, uint8_t rb) noexcept
        : kingFrom(kf), kingTo(kt), rookFrom(rf), rookTo(rt), rightBit(rb) {}
};

// Pre-computed castling options for the 5x6 variant
// These are determined at startup based on king/rook positions
inline constexpr int MAX_CASTLING_OPTIONS = 4;
