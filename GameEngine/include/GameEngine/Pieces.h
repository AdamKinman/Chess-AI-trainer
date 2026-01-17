#pragma once

#include <cstddef>
#include <functional>
#include <string>

#include <GameEngine/Util.h>

#define PIECE_LIST(X) \
    X(king,   KingMovement) \
    X(queen,  QueenMovement) \
    X(rook,   RookMovement) \
    X(bishop, BishopMovement) \
    X(knight, KnightMovement) \
    X(pawn,   PawnMovement)

enum class PieceType {
#define X(name, movementClass) name,
    PIECE_LIST(X)
#undef X
};

struct PieceTypeHash {
    std::size_t operator()(PieceType p) const noexcept;
};

class PieceOnBoard {
private:
    const PieceType type;
    const Color color;

public:
    PieceOnBoard(PieceType t, Color c);

    PieceType getType() const;
    Color getColor() const;

    bool operator==(const PieceOnBoard& other) const noexcept;
    bool operator!=(const PieceOnBoard& other) const noexcept;
};

struct PieceOnBoardHash {
    std::size_t operator()(const PieceOnBoard& p) const noexcept;
};

