#include <GameEngine/Zobrist.h>
#include <random>

const Zobrist& Zobrist::instance() {
    static Zobrist inst;
    return inst;
}

Zobrist::Zobrist() {
    // Use a fixed seed for reproducibility
    std::mt19937_64 rng(0xDEADBEEF12345678ULL);

    for (int sq = 0; sq < BOARD_SIZE; ++sq) {
        for (int p = 0; p < 12; ++p) {
            m_pieceSquare[sq][p] = rng();
        }
    }

    m_sideToMove = rng();

    for (int i = 0; i < 4; ++i) {
        m_castling[i] = rng();
    }

    for (int i = 0; i < BOARD_WIDTH; ++i) {
        m_enPassant[i] = rng();
    }
}
