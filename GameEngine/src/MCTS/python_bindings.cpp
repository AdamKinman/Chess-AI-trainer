// MCTS Python bindings - designed to be added to GameEnginePython module
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>

#include <GameEngine/Board.h>
#include <GameEngine/BoardConfig.h>
#include <GameEngine/CompactMove.h>
#include <GameEngine/Game.h>

#include <MCTS/MCTS.h>
#include <MCTS/MoveEncoder.h>
#include <MCTS/SelfPlayWorker.h>
#include <MCTS/Types.h>

namespace py = pybind11;

using namespace mcts;

// Convert Python callback to C++ callback
// Python callback signature: (boards: List[numpy], move_indices: List[List[int]]) -> List[Dict]
// We pass encoded move indices instead of CompactMove objects to avoid type registration issues
static BatchEvalCallback wrapPythonCallback(py::function pyCallback) {
    return [pyCallback](
        const std::vector<const Board*>& boards,
        const std::vector<std::vector<CompactMove>>& legalMoves
    ) -> std::vector<EvalResult> {
        py::gil_scoped_acquire gil;
        
        // Convert boards to numpy arrays
        py::list boardsList;
        for (const Board* board : boards) {
            // Create (13, H, W) float32 array (no knights in this variant):
            // 10 piece planes (5 types x 2 colors) + side-to-move + repetition (0 during search) + halfmove clock
            constexpr int NUM_PLANES = 13;
            
            // Piece type mapping: original (0-5) to new (0-4), skipping knight (index 4)
            // Original: 0=king, 1=queen, 2=rook, 3=bishop, 4=knight, 5=pawn
            // New:      0=king, 1=queen, 2=rook, 3=bishop, 4=pawn
            constexpr int PIECE_TYPE_MAP[6] = {0, 1, 2, 3, -1, 4};  // -1 for knight
            
            auto arr = py::array_t<float>({NUM_PLANES, BOARD_HEIGHT, BOARD_WIDTH});
            auto buf = arr.mutable_unchecked<3>();
            
            // Zero-initialize
            for (int p = 0; p < NUM_PLANES; ++p) {
                for (int y = 0; y < BOARD_HEIGHT; ++y) {
                    for (int x = 0; x < BOARD_WIDTH; ++x) {
                        buf(p, y, x) = 0.0f;
                    }
                }
            }
            
            // Fill piece positions
            const auto& squares = board->squares();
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

            // Side-to-move plane (plane 10)
            const float stm = (board->sideToMove() == Color::White) ? 1.0f : 0.0f;
            for (int y = 0; y < BOARD_HEIGHT; ++y) {
                for (int x = 0; x < BOARD_WIDTH; ++x) {
                    buf(10, y, x) = stm;
                }
            }
            
            // Repetition plane (plane 11) - set to 0 during MCTS search
            // (we don't have history context here, but MCTS handles repetition internally)
            // This plane will be non-zero in training examples where we have full history
            for (int y = 0; y < BOARD_HEIGHT; ++y) {
                for (int x = 0; x < BOARD_WIDTH; ++x) {
                    buf(11, y, x) = 0.0f;
                }
            }
            
            // Halfmove clock plane (plane 12) - normalized to [0, 1]
            float halfmoveNorm = std::min(static_cast<float>(board->halfmoveClock()) / 100.0f, 1.0f);
            for (int y = 0; y < BOARD_HEIGHT; ++y) {
                for (int x = 0; x < BOARD_WIDTH; ++x) {
                    buf(12, y, x) = halfmoveNorm;
                }
            }
            
            boardsList.append(arr);
        }
        
        // Convert moves to encoded policy indices (ints)
        py::list moveIndicesList;
        for (const auto& moves : legalMoves) {
            py::list indicesForPos;
            for (const auto& move : moves) {
                int idx = MoveEncoder::encode(move);
                // All legal moves should encode - if not, this is a bug
                if (idx == MoveEncoder::INVALID_INDEX) {
                    throw std::runtime_error("MoveEncoder: Failed to encode legal move from " + 
                        std::to_string(move.from) + " to " + std::to_string(move.to));
                }
                indicesForPos.append(idx);
            }
            moveIndicesList.append(indicesForPos);
        }
        
        // Call Python with (boards, move_indices)
        py::object resultObj = pyCallback(boardsList, moveIndicesList);
        py::list results = resultObj.cast<py::list>();
        
        // Convert results back to C++
        std::vector<EvalResult> evalResults;
        evalResults.reserve(results.size());
        
        for (size_t i = 0; i < results.size(); ++i) {
            py::dict res = results[i].cast<py::dict>();
            EvalResult er;
            er.value = res["value"].cast<float>();
            er.policy = res["policy"].cast<std::vector<float>>();
            evalResults.push_back(std::move(er));
        }
        
        return evalResults;
    };
}

// Function to add MCTS bindings to the main module
void init_mcts_bindings(py::module_& m) {
    // Initialize MoveEncoder lookup tables
    MoveEncoder::initialize();
    
    // Export constants
    m.attr("POLICY_SIZE") = MoveEncoder::POLICY_SIZE;

    // DrawReason
    py::enum_<DrawReason>(m, "DrawReason")
        .value("None", DrawReason::None)
        .value("ThreefoldRepetition", DrawReason::ThreefoldRepetition)
        .value("FiftyMoveRule", DrawReason::FiftyMoveRule)
        .value("MaxMoves", DrawReason::MaxMoves)
        .value("StalemateOrOther", DrawReason::StalemateOrOther)
        .export_values();
    
    // MCTSConfig
    py::class_<MCTSConfig>(m, "MCTSConfig")
        .def(py::init<>())
        .def_readwrite("num_simulations", &MCTSConfig::numSimulations)
        .def_readwrite("cpuct", &MCTSConfig::cpuct)
        .def_readwrite("dirichlet_alpha", &MCTSConfig::dirichletAlpha)
        .def_readwrite("dirichlet_eps", &MCTSConfig::dirichletEps)
        .def_readwrite("temperature", &MCTSConfig::temperature)
        .def_readwrite("temp_drop_move", &MCTSConfig::tempDropMove)
        .def_readwrite("batch_size", &MCTSConfig::batchSize)
        .def_readwrite("add_noise", &MCTSConfig::addNoise)
        // FPU (First Play Urgency) settings
        .def_readwrite("fpu_reduction", &MCTSConfig::fpuReduction)
        .def_readwrite("use_fpu", &MCTSConfig::useFpu)
        // Draw detection settings
        .def_readwrite("max_game_moves", &MCTSConfig::maxGameMoves)
        .def_readwrite("fifty_move_limit", &MCTSConfig::fiftyMoveLimit);
    
    // TrainingExample
    py::class_<TrainingExample>(m, "TrainingExample")
        .def(py::init<>())
        .def_readonly("board_planes", &TrainingExample::boardPlanes)
        .def_readonly("policy", &TrainingExample::policy)
        .def_readonly("outcome", &TrainingExample::outcome)
        .def_readonly("move_index", &TrainingExample::moveIndex)
        .def("get_board_tensor", [](const TrainingExample& ex) {
            // Return as (13, H, W) numpy array (10 pieces + stm + repetition + halfmove)
            constexpr int NUM_PLANES = 13;
            auto arr = py::array_t<float>({NUM_PLANES, BOARD_HEIGHT, BOARD_WIDTH});
            auto buf = arr.mutable_unchecked<3>();
            size_t idx = 0;
            for (int p = 0; p < NUM_PLANES; ++p) {
                for (int y = 0; y < BOARD_HEIGHT; ++y) {
                    for (int x = 0; x < BOARD_WIDTH; ++x) {
                        buf(p, y, x) = (idx < ex.boardPlanes.size()) ? ex.boardPlanes[idx] : 0.0f;
                        ++idx;
                    }
                }
            }
            return arr;
        })
        .def("get_policy_tensor", [](const TrainingExample& ex) {
            return py::array_t<float>(ex.policy.size(), ex.policy.data());
        });
    
    // GameResult
    py::class_<GameResult>(m, "GameResult")
        .def(py::init<>())
        .def_readonly("examples", &GameResult::examples)
        .def_readonly("winner", &GameResult::winner)
        .def_readonly("draw_reason", &GameResult::drawReason)
        .def_readonly("num_moves", &GameResult::numMoves)
        .def_readonly("game_id", &GameResult::gameId);
    
    // EvalResult
    py::class_<EvalResult>(m, "EvalResult")
        .def(py::init<>())
        .def_readwrite("value", &EvalResult::value)
        .def_readwrite("policy", &EvalResult::policy);
    
    // MoveEncoder - compact move encoding (430 valid moves for 5x6 board)
    // Only expose functions that don't require CompactMove type
    py::class_<MoveEncoder>(m, "MoveEncoder")
        .def_static("encode_squares", py::overload_cast<int, int>(&MoveEncoder::encode),
            py::arg("from_sq"), py::arg("to_sq"),
            "Encode a move from (from_sq, to_sq) to policy index")
        .def_static("decode", [](int index) {
            int fromSq, toSq;
            bool valid = MoveEncoder::decode(index, fromSq, toSq);
            if (!valid) return py::make_tuple(-1, -1);
            return py::make_tuple(fromSq, toSq);
        }, py::arg("index"), "Decode policy index to (from_sq, to_sq)")
        .def_static("is_valid_move", &MoveEncoder::isValidMove,
            py::arg("from_sq"), py::arg("to_sq"),
            "Check if a move is encodable")
        .def_static("flip_vertical", &MoveEncoder::flipVertical,
            py::arg("index"),
            "Flip a move index vertically (for data augmentation)")
        .def_static("get_flip_table", []() {
            // Return flip table as numpy array for efficient batch operations in Python
            const auto& table = MoveEncoder::getFlipTable();
            auto arr = py::array_t<int16_t>(table.size());
            auto buf = arr.mutable_data();
            for (size_t i = 0; i < table.size(); ++i) {
                buf[i] = table[i];
            }
            return arr;
        }, "Get the complete flip lookup table as numpy array (for batch augmentation)");
    
    // MCTS class - Monte Carlo Tree Search
    py::class_<MCTS>(m, "MCTS")
        .def(py::init<const MCTSConfig&>(), py::arg("config"))
        .def("set_eval_callback", [](MCTS& mcts, py::function callback) {
            mcts.setEvalCallback(wrapPythonCallback(callback));
        })
        .def("search", &MCTS::search, py::arg("game"),
             py::call_guard<py::gil_scoped_release>(),
             "Run MCTS search and return visit distribution over legal moves")
        .def("get_legal_moves", &MCTS::getLegalMoves,
             py::return_value_policy::reference_internal,
             "Get legal moves for last search (in same order as visit distribution)")
        .def("select_move", &MCTS::selectMove, py::arg("temperature"),
             "Select a move based on visit distribution and temperature")
        .def("get_full_policy", &MCTS::getFullPolicy,
             "Get full policy vector (for training)")
        .def("reset", &MCTS::reset, "Reset tree for new game")
        .def_property_readonly("num_simulations", &MCTS::getNumSimulations)
        .def_property_readonly("tree_size", &MCTS::getTreeSize);

    // SelfPlayWorker - main interface for self-play training
    py::class_<SelfPlayWorker>(m, "SelfPlayWorker")
        .def(py::init<const MCTSConfig&>(), py::arg("config"))
        .def("set_eval_callback", [](SelfPlayWorker& worker, py::function callback) {
            worker.setEvalCallback(wrapPythonCallback(callback));
        })
        .def("play_game", &SelfPlayWorker::playGame,
             py::call_guard<py::gil_scoped_release>())
        .def("play_games", &SelfPlayWorker::playGames, py::arg("num_games"),
             py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("config", 
            py::overload_cast<>(&SelfPlayWorker::config),
            py::return_value_policy::reference_internal)
        .def_property_readonly("games_played", &SelfPlayWorker::gamesPlayed)
        .def_property_readonly("total_moves", &SelfPlayWorker::totalMoves);
}
