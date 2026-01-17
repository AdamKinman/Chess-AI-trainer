#include <GameEngine/Util.h>

std::size_t integerPairHash::operator()(const std::pair<int, int>& p) const noexcept {
    const int x = p.first >= 0 ? p.first * 2 : -p.first * 2 - 1;
    const int y = p.second >= 0 ? p.second * 2 : -p.second * 2 - 1;
    const int s = x + y;
    return (s * (s + 1)) / 2 + y;
}

Vector2d::Vector2d(int x, int y) : x(x), y(y) {}

Vector2d Vector2d::operator+(const Vector2d& other) const {
    return Vector2d(x + other.x, y + other.y);
}

Vector2d Vector2d::operator-(const Vector2d& other) const {
    return Vector2d(x - other.x, y - other.y);
}

Vector2d Vector2d::operator*(int scalar) const {
    return Vector2d(x * scalar, y * scalar);
}

bool Vector2d::operator==(const Vector2d& other) const noexcept {
    return x == other.x && y == other.y;
}

bool Vector2d::operator!=(const Vector2d& other) const noexcept {
    return !(*this == other);
}

std::size_t Vector2dHash::operator()(const Vector2d& v) const noexcept {
    return integerPairHash()(std::make_pair(v.getX(), v.getY()));
}

std::size_t PairVector2dHash::operator()(const std::pair<Vector2d, Vector2d>& p) const noexcept {
    std::size_t h1 = Vector2dHash()(p.first);
    std::size_t h2 = Vector2dHash()(p.second);
    return h1 ^ (h2 << 1);
}