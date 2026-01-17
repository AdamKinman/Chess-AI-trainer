#pragma once

#include <cstddef>
#include <functional>
#include <utility>

enum class Color { White, Black };

struct integerPairHash {
    std::size_t operator()(const std::pair<int, int>& p) const noexcept;
};

class Vector2d {
private:
    int x;
    int y;

public:
    Vector2d(int x, int y);

    inline int getX() const { return x; }
    inline int getY() const { return y; }

    Vector2d operator+(const Vector2d& other) const;
    Vector2d operator-(const Vector2d& other) const;
    Vector2d operator*(int scalar) const;

    bool operator==(const Vector2d& other) const noexcept;
    bool operator!=(const Vector2d& other) const noexcept;
};

struct Vector2dHash {
    std::size_t operator()(const Vector2d& v) const noexcept;
};

struct PairVector2dHash {
    std::size_t operator()(const std::pair<Vector2d, Vector2d>& p) const noexcept;
};

struct VectorUCharHash {
    std::size_t operator()(const std::vector<unsigned char>& v) const noexcept;
};