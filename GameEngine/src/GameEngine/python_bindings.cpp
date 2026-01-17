#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include <GameEngine/BoardConfig.h>
#include <GameEngine/CompactMove.h>
#include <GameEngine/Board.h>
#include <GameEngine/Game.h>
#include <GameEngine/GameState.h>
#include <GameEngine/Pieces.h>
#include <GameEngine/Types.h>
#include <GameEngine/Util.h>

namespace py = pybind11;

// Forward declaration of MCTS bindings initializer (defined in src/MCTS/python_bindings.cpp)
void init_mcts_bindings(py::module_& m);

PYBIND11_MODULE(_GameEnginePython, m) {
    m.doc() = "ML_sak GameEngine Python bindings (includes MCTS)";

    py::enum_<Color>(m, "Color")
        .value("White", Color::White)
        .value("Black", Color::Black)
        .export_values();

    py::enum_<GameState>(m, "GameState")
        .value("Ongoing", GameState::Ongoing)
        .value("Draw", GameState::Draw)
        .value("WhiteVictory", GameState::WhiteVictory)
        .value("BlackVictory", GameState::BlackVictory)
        .value("NotStarted", GameState::NotStarted)
        .export_values();

    py::enum_<PieceType>(m, "PieceType")
        .value("king", PieceType::king)
        .value("queen", PieceType::queen)
        .value("rook", PieceType::rook)
        .value("bishop", PieceType::bishop)
        .value("knight", PieceType::knight)
        .value("pawn", PieceType::pawn)
        .export_values();

    py::class_<PieceOnBoard>(m, "PieceOnBoard")
        .def(py::init<PieceType, Color>(), py::arg("type"), py::arg("color"))
        .def("getType", &PieceOnBoard::getType)
        .def("getColor", &PieceOnBoard::getColor)
        .def("__eq__", [](const PieceOnBoard& a, const PieceOnBoard& b) { return a == b; }, py::is_operator())
        .def("__hash__", [](const PieceOnBoard& p) { return static_cast<std::size_t>(PieceOnBoardHash{}(p)); })
        .def("__repr__", [](const PieceOnBoard& p) {
            const std::string color = (p.getColor() == Color::White) ? "White" : "Black";
            return "PieceOnBoard(" + std::to_string(static_cast<int>(p.getType())) + ", " + color + ")";
        });

    py::class_<Vector2d>(m, "Vector2d")
        .def(py::init<int, int>(), py::arg("x"), py::arg("y"))
        .def_property_readonly("x", &Vector2d::getX)
        .def_property_readonly("y", &Vector2d::getY)
        .def("__eq__", [](const Vector2d& a, const Vector2d& b) { return a == b; }, py::is_operator())
        .def("__hash__", [](const Vector2d& v) { return static_cast<std::size_t>(Vector2dHash{}(v)); })
        .def("__repr__", [](const Vector2d& v) {
            return "Vector2d(" + std::to_string(v.getX()) + ", " + std::to_string(v.getY()) + ")";
        });

    // ========== CANONICAL ENGINE API ==========

    // Board configuration constants
    m.attr("BOARD_WIDTH") = BOARD_WIDTH;
    m.attr("BOARD_HEIGHT") = BOARD_HEIGHT;
    m.attr("BOARD_SIZE") = BOARD_SIZE;

    // Piece encoding constants
    m.attr("PIECE_NONE") = PIECE_NONE;
    m.attr("PIECE_KING") = PIECE_KING;
    m.attr("PIECE_QUEEN") = PIECE_QUEEN;
    m.attr("PIECE_ROOK") = PIECE_ROOK;
    m.attr("PIECE_BISHOP") = PIECE_BISHOP;
    m.attr("PIECE_KNIGHT") = PIECE_KNIGHT;
    m.attr("PIECE_PAWN") = PIECE_PAWN;
    m.attr("PIECE_COLOR_BIT") = PIECE_COLOR_BIT;

    // CompactMove - efficient move representation
    py::class_<CompactMove>(m, "CompactMove")
        .def(py::init<>())
        .def(py::init<uint8_t, uint8_t, uint8_t, uint8_t>(),
             py::arg("from_sq"), py::arg("to_sq"), py::arg("flags") = 0, py::arg("extra") = 0)
        .def(py::init<int, int, int, int, uint8_t, uint8_t>(),
             py::arg("fx"), py::arg("fy"), py::arg("tx"), py::arg("ty"),
             py::arg("flags") = 0, py::arg("extra") = 0)
        .def_readonly("from_sq", &CompactMove::from)
        .def_readonly("to_sq", &CompactMove::to)
        .def_readonly("flags", &CompactMove::flags)
        .def_readonly("extra", &CompactMove::extra)
        .def_property_readonly("from_x", &CompactMove::fromX)
        .def_property_readonly("from_y", &CompactMove::fromY)
        .def_property_readonly("to_x", &CompactMove::toX)
        .def_property_readonly("to_y", &CompactMove::toY)
        .def_property_readonly("is_capture", &CompactMove::isCapture)
        .def_property_readonly("is_promotion", &CompactMove::isPromotion)
        .def_property_readonly("is_castling", &CompactMove::isCastling)
        .def_property_readonly("is_en_passant", &CompactMove::isEnPassant)
        .def("__eq__", &CompactMove::operator==)
        .def("__repr__", [](const CompactMove& m) {
            return "CompactMove(" + std::to_string(m.fromX()) + "," + std::to_string(m.fromY()) +
                   " -> " + std::to_string(m.toX()) + "," + std::to_string(m.toY()) + ")";
        });

    // Move flags
    m.attr("FLAG_NONE") = CompactMove::FLAG_NONE;
    m.attr("FLAG_CAPTURE") = CompactMove::FLAG_CAPTURE;
    m.attr("FLAG_PROMOTION") = CompactMove::FLAG_PROMOTION;
    m.attr("FLAG_CASTLING") = CompactMove::FLAG_CASTLING;
    m.attr("FLAG_EN_PASSANT") = CompactMove::FLAG_EN_PASSANT;
    m.attr("FLAG_DOUBLE_PAWN") = CompactMove::FLAG_DOUBLE_PAWN;

    // Board - high-performance board with flat array storage
    py::class_<Board>(m, "Board")
        .def(py::init<bool>(), py::arg("default_start") = true)
        // Zero-copy tensor export - returns numpy array viewing internal data
        .def("to_tensor_u8", [](const Board& board) {
            // Return a copy as numpy array (board data is small, copy is fast)
            auto arr = py::array_t<uint8_t>({BOARD_HEIGHT, BOARD_WIDTH});
            auto buf = arr.mutable_unchecked<2>();
            const auto& squares = board.squares();
            for (int y = 0; y < BOARD_HEIGHT; ++y) {
                for (int x = 0; x < BOARD_WIDTH; ++x) {
                    buf(y, x) = squares[toIndex(x, y)];
                }
            }
            return arr;
        }, "Return board as (H,W) uint8 numpy array with piece codes")
        // Multi-plane tensor for neural network input
        .def("to_planes_f32", [](const Board& board) {
            // 13 planes (no knights in this variant):
            // - 10 piece planes: 5 piece types x 2 colors (king, queen, rook, bishop, pawn)
            // - 1 side-to-move plane (plane 10)
            // - 2 placeholder planes (11, 12) for repetition/halfmove (set to 0)
            // For full training planes with repetition + halfmove, use SelfPlayWorker.
            
            // Piece type mapping: original (0-5) to new (0-4), skipping knight (index 4)
            // Original: 0=king, 1=queen, 2=rook, 3=bishop, 4=knight, 5=pawn
            // New:      0=king, 1=queen, 2=rook, 3=bishop, 4=pawn
            constexpr int PIECE_TYPE_MAP[6] = {0, 1, 2, 3, -1, 4};  // -1 for knight
            
            auto arr = py::array_t<float>({13, BOARD_HEIGHT, BOARD_WIDTH});
            auto buf = arr.mutable_unchecked<3>();
            // Zero-initialize
            for (int p = 0; p < 13; ++p) {
                for (int y = 0; y < BOARD_HEIGHT; ++y) {
                    for (int x = 0; x < BOARD_WIDTH; ++x) {
                        buf(p, y, x) = 0.0f;
                    }
                }
            }
            // Fill piece positions
            const auto& squares = board.squares();
            for (int y = 0; y < BOARD_HEIGHT; ++y) {
                for (int x = 0; x < BOARD_WIDTH; ++x) {
                    uint8_t piece = squares[toIndex(x, y)];
                    if (piece != PIECE_NONE) {
                        int originalType = (piece & PIECE_TYPE_MASK) - 1; // 0-5
                        int mappedType = PIECE_TYPE_MAP[originalType];
                        if (mappedType < 0) continue;  // Skip knight pieces
                        
                        int color = (piece & PIECE_COLOR_BIT) ? 1 : 0;
                        int plane = mappedType + color * 5;
                        buf(plane, y, x) = 1.0f;
                    }
                }
            }

            // Side-to-move plane (plane 10, all ones for White, zeros for Black)
            const float stm = (board.sideToMove() == Color::White) ? 1.0f : 0.0f;
            for (int y = 0; y < BOARD_HEIGHT; ++y) {
                for (int x = 0; x < BOARD_WIDTH; ++x) {
                    buf(10, y, x) = stm;
                }
            }
            // Planes 11 (repetition) and 12 (halfmove clock) remain 0
            return arr;
        }, "Return board as (13,H,W) float32 tensor with piece type planes + side-to-move")
        .def("hash", &Board::hash)
        .def("side_to_move", &Board::sideToMove)
        .def("has_piece_at", py::overload_cast<int, int>(&Board::hasPieceAt, py::const_))
        .def("piece_at", py::overload_cast<int, int>(&Board::pieceAt, py::const_))
        .def("is_in_check", &Board::isInCheck)
        .def("is_square_attacked", py::overload_cast<int, int, Color>(&Board::isSquareAttacked, py::const_))
        .def_static("width", []() { return BOARD_WIDTH; })
        .def_static("height", []() { return BOARD_HEIGHT; });

    // Game - high-performance game for MCTS
    py::class_<Game>(m, "Game")
        .def(py::init<bool>(), py::arg("default_start") = true)
        .def(py::init<Board>(), py::arg("board"))
        .def("start", &Game::start)
        // Expand with GIL released for parallel MCTS
        .def("expand", &Game::expand, py::call_guard<py::gil_scoped_release>())
        .def("is_expanded", &Game::isExpanded)
        .def("get_game_state", &Game::getGameState)
        .def("get_turn", &Game::getTurn)
        .def("get_turn_color", &Game::getTurnColor)
        .def("get_hash", &Game::getHash)
        .def("is_valid_move", py::overload_cast<int, int, int, int>(&Game::isValidMove))
        .def("is_valid_move", py::overload_cast<const CompactMove&>(&Game::isValidMove))
        .def("play_move", py::overload_cast<int, int, int, int>(&Game::playMove))
        .def("play_move", py::overload_cast<const CompactMove&>(&Game::playMove))
        .def("undo_last_move", &Game::undoLastMove)
        .def("is_in_check", py::overload_cast<>(&Game::isInCheck, py::const_))
        .def("has_piece_at", &Game::hasPieceAt)
        .def("get_piece_at", &Game::getPieceCodeAt)
        .def("make_root", &Game::makeRoot)
        .def_static("board_width", []() { return BOARD_WIDTH; })
        .def_static("board_height", []() { return BOARD_HEIGHT; })
        // Get legal moves as list of CompactMove
        .def("get_legal_moves", [](Game& game) {
            if (!game.isExpanded()) {
                game.expand();
            }
            return game.getLegalMoveList();
        })
        // Get board tensor directly (most efficient path for NN)
        .def("get_board_tensor_u8", [](const Game& game) {
            auto arr = py::array_t<uint8_t>({BOARD_HEIGHT, BOARD_WIDTH});
            auto buf = arr.mutable_unchecked<2>();
            const auto& squares = game.getBoard().squares();
            for (int y = 0; y < BOARD_HEIGHT; ++y) {
                for (int x = 0; x < BOARD_WIDTH; ++x) {
                    buf(y, x) = squares[toIndex(x, y)];
                }
            }
            return arr;
        })
        .def("get_board_planes_f32", [](const Game& game) {
            // Piece type mapping: original (0-5) to new (0-4), skipping knight (index 4)
            constexpr int PIECE_TYPE_MAP[6] = {0, 1, 2, 3, -1, 4};  // -1 for knight
            
            const Board& board = game.getBoard();
            auto arr = py::array_t<float>({13, BOARD_HEIGHT, BOARD_WIDTH});
            auto buf = arr.mutable_unchecked<3>();
            for (int p = 0; p < 13; ++p) {
                for (int y = 0; y < BOARD_HEIGHT; ++y) {
                    for (int x = 0; x < BOARD_WIDTH; ++x) {
                        buf(p, y, x) = 0.0f;
                    }
                }
            }
            const auto& squares = board.squares();
            for (int y = 0; y < BOARD_HEIGHT; ++y) {
                for (int x = 0; x < BOARD_WIDTH; ++x) {
                    uint8_t piece = squares[toIndex(x, y)];
                    if (piece != PIECE_NONE) {
                        int originalType = (piece & PIECE_TYPE_MASK) - 1;
                        int mappedType = PIECE_TYPE_MAP[originalType];
                        if (mappedType < 0) continue;  // Skip knight pieces
                        
                        int color = (piece & PIECE_COLOR_BIT) ? 1 : 0;
                        int plane = mappedType + color * 5;
                        buf(plane, y, x) = 1.0f;
                    }
                }
            }

            // Side-to-move plane (plane 10, all ones for White, zeros for Black)
            const float stm = (board.sideToMove() == Color::White) ? 1.0f : 0.0f;
            for (int y = 0; y < BOARD_HEIGHT; ++y) {
                for (int x = 0; x < BOARD_WIDTH; ++x) {
                    buf(10, y, x) = stm;
                }
            }
            // Planes 11 (repetition) and 12 (halfmove clock) remain 0
            return arr;
        })
        .def("get_board", &Game::getBoard, py::return_value_policy::reference_internal);

    // Utility function for batch tensor conversion
    m.def("boards_to_tensor_batch", [](const std::vector<Game*>& games) {
        // Piece type mapping: original (0-5) to new (0-4), skipping knight (index 4)
        constexpr int PIECE_TYPE_MAP[6] = {0, 1, 2, 3, -1, 4};  // -1 for knight
        
        int n = static_cast<int>(games.size());
        auto arr = py::array_t<float>({n, 13, BOARD_HEIGHT, BOARD_WIDTH});
        auto buf = arr.mutable_unchecked<4>();

        // Can release GIL for the actual computation after array is created
        for (int i = 0; i < n; ++i) {
            const auto& squares = games[i]->getBoard().squares();
            // Zero-init planes
            for (int p = 0; p < 13; ++p) {
                for (int y = 0; y < BOARD_HEIGHT; ++y) {
                    for (int x = 0; x < BOARD_WIDTH; ++x) {
                        buf(i, p, y, x) = 0.0f;
                    }
                }
            }
            // Fill piece positions
            for (int y = 0; y < BOARD_HEIGHT; ++y) {
                for (int x = 0; x < BOARD_WIDTH; ++x) {
                    uint8_t piece = squares[toIndex(x, y)];
                    if (piece != PIECE_NONE) {
                        int originalType = (piece & PIECE_TYPE_MASK) - 1;
                        int mappedType = PIECE_TYPE_MAP[originalType];
                        if (mappedType < 0) continue;  // Skip knight pieces
                        
                        int color = (piece & PIECE_COLOR_BIT) ? 1 : 0;
                        int plane = mappedType + color * 5;
                        buf(i, plane, y, x) = 1.0f;
                    }
                }
            }

            // Side-to-move plane (plane 10, all ones for White, zeros for Black)
            const float stm = (games[i]->getBoard().sideToMove() == Color::White) ? 1.0f : 0.0f;
            for (int y = 0; y < BOARD_HEIGHT; ++y) {
                for (int x = 0; x < BOARD_WIDTH; ++x) {
                    buf(i, 10, y, x) = stm;
                }
            }
            // Planes 11 (repetition) and 12 (halfmove clock) remain 0
        }
        return arr;
    }, py::arg("games"), "Convert batch of games to (N,13,H,W) float32 tensor");

    // Add MCTS bindings to this module
    init_mcts_bindings(m);
}
