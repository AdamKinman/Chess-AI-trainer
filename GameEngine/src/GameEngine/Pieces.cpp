#include <GameEngine/Pieces.h>

std::size_t PieceTypeHash::operator()(PieceType p) const noexcept {
    return std::hash<char>()(static_cast<char>(p));
}

PieceOnBoard::PieceOnBoard(PieceType t, Color c) : type(t), color(c) {}

PieceType PieceOnBoard::getType() const { return type; }

Color PieceOnBoard::getColor() const { return color; }

bool PieceOnBoard::operator==(const PieceOnBoard& other) const noexcept {
    return type == other.type && color == other.color;
}

bool PieceOnBoard::operator!=(const PieceOnBoard& other) const noexcept {
    return !(*this == other);
}

std::size_t PieceOnBoardHash::operator()(const PieceOnBoard& p) const noexcept {
    return integerPairHash()(std::make_pair(static_cast<int>(p.getType()), static_cast<int>(p.getColor())));
}
