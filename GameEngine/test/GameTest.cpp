#include <GameEngine/Game.h>
#include <GameEngine/Board.h>
#include <GameEngine/BoardConfig.h>

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct TestCase {
	std::string name;
	void (*fn)();
};

static std::vector<TestCase>& registry() {
	static std::vector<TestCase> tests;
	return tests;
}

struct Register {
	Register(std::string name, void (*fn)()) {
		registry().push_back(TestCase{std::move(name), fn});
	}
};

static void fail(const std::string& message) {
	throw std::runtime_error(message);
}

static void expand(Game& game) {
	game.expand();
}

#define TEST(name) \
	static void name(); \
	static Register reg_##name(#name, &name); \
	static void name()

#define EXPECT_TRUE(expr) \
	do { \
		if(!(expr)) { \
			fail(std::string("EXPECT_TRUE failed: ") + #expr); \
		} \
	} while(false)

#define EXPECT_FALSE(expr) EXPECT_TRUE(!(expr))

#define EXPECT_EQ(a, b) \
	do { \
		const auto& _a = (a); \
		const auto& _b = (b); \
		if(!(_a == _b)) { \
			fail(std::string("EXPECT_EQ failed: ") + #a + " == " + #b); \
		} \
	} while(false)

// Helper: check piece at position
static bool hasPiece(const Game& game, int x, int y, PieceType type, Color color) {
	uint8_t code = game.getPieceCodeAt(x, y);
	if (code == PIECE_NONE) return false;
	return Board::decodePieceType(code) == type && 
	       Board::decodePieceColor(code) == color;
}

TEST(Game_RejectsMovingOpponentPiece_OnTurn0) {
	Game game(true);
	game.start();
	expand(game);
	EXPECT_FALSE(game.isValidMove(0, 1, 0, 2)); // black pawn on white's turn
}

TEST(Game_WhitePawnForwardMove_UpdatesTurnAndBoard) {
	Game game(true);
	game.start();
	expand(game);

	EXPECT_TRUE(game.isValidMove(0, 4, 0, 3)); // white pawn forward
	game.playMove(0, 4, 0, 3);
	expand(game);

	EXPECT_EQ(game.getTurn(), 1);
	EXPECT_TRUE(game.getTurnColor() == Color::Black);
	EXPECT_TRUE(game.isValidMove(0, 1, 0, 2)); // black pawn forward
	game.playMove(0, 1, 0, 2);
	expand(game);

	EXPECT_TRUE(game.getTurnColor() == Color::White);
	// Forward move into occupied square should be invalid for pawn
	EXPECT_FALSE(game.isValidMove(0, 3, 0, 2));
}

TEST(Game_RookMove_BlockedThenUnblocked) {
	Game game(true);
	game.start();
	expand(game);

	// Initially blocked by own pawn at (0,4)
	EXPECT_FALSE(game.isValidMove(0, 5, 0, 4));

	// Unblock rook by moving pawn out of the way, then make a black move to return to white
	game.playMove(0, 4, 0, 3);
	expand(game);
	game.playMove(1, 1, 1, 2);
	expand(game);

	EXPECT_TRUE(game.getTurnColor() == Color::White);
	EXPECT_TRUE(game.isValidMove(0, 5, 0, 4));
}

TEST(Game_DoesNotAllowStaleSpecialMoveCapture_PawnDoubleMove) {
	Game game(true);
	game.start();
	expand(game);

	// White keeps pawn at (0,4) on its start square.
	// Turn 0: play a different move.
	EXPECT_TRUE(game.isValidMove(1, 4, 1, 3));
	game.playMove(1, 4, 1, 3);
	expand(game);

	// Turn 1 (black): move pawn into the square that would otherwise be a legal white double-move destination.
	EXPECT_TRUE(game.getTurnColor() == Color::Black);
	EXPECT_TRUE(game.isValidMove(0, 1, 0, 2));
	game.playMove(0, 1, 0, 2);
	expand(game);

	// Turn 2 (white): the double forward pawn move should NOT be able to capture.
	EXPECT_TRUE(game.getTurnColor() == Color::White);
	EXPECT_FALSE(game.isValidMove(0, 4, 0, 2));
}

TEST(Game_Castling_SpecialMove_SwapsPieces_AndUndoRestoresStateAndRights) {
	Game game(true);
	game.start();
	expand(game);

	// On the default 5x6 board, castling is a special move where the king moves onto
	// the rook square and the rook shifts next to it.
	EXPECT_TRUE(game.getTurnColor() == Color::White);
	EXPECT_TRUE(game.isValidMove(1, 5, 0, 5));
	game.playMove(1, 5, 0, 5);
	expand(game);

	EXPECT_TRUE(game.getTurnColor() == Color::Black);
	EXPECT_TRUE(hasPiece(game, 0, 5, PieceType::king, Color::White));
	EXPECT_TRUE(hasPiece(game, 1, 5, PieceType::rook, Color::White));

	// Undo should restore both board and special-rule state, so castling is again available.
	game.undoLastMove();
	expand(game);
	EXPECT_TRUE(game.getTurnColor() == Color::White);
	EXPECT_TRUE(hasPiece(game, 1, 5, PieceType::king, Color::White));
	EXPECT_TRUE(hasPiece(game, 0, 5, PieceType::rook, Color::White));
	EXPECT_TRUE(game.isValidMove(1, 5, 0, 5));
}

TEST(Game_EnPassant_Capture_RemovesPawn_AndUndoRestoresBoardAndRuleState) {
	Game game(true);
	game.start();
	expand(game);

	// Prepare: move white pawn to (0,3)
	EXPECT_TRUE(game.isValidMove(0, 4, 0, 3));
	game.playMove(0, 4, 0, 3);
	expand(game);

	// Black double-moves pawn from (1,1) to (1,3), enabling en passant at (1,2)
	EXPECT_TRUE(game.getTurnColor() == Color::Black);
	EXPECT_TRUE(game.isValidMove(1, 1, 1, 3));
	game.playMove(1, 1, 1, 3);
	expand(game);

	EXPECT_TRUE(game.getTurnColor() == Color::White);
	EXPECT_TRUE(game.isValidMove(0, 3, 1, 2));
	game.playMove(0, 3, 1, 2);
	expand(game);

	EXPECT_TRUE(game.getTurnColor() == Color::Black);
	EXPECT_TRUE(hasPiece(game, 1, 2, PieceType::pawn, Color::White));
	EXPECT_FALSE(game.hasPieceAt(0, 3));
	EXPECT_FALSE(game.hasPieceAt(1, 3)); // captured pawn removed

	game.undoLastMove();
	expand(game);
	EXPECT_TRUE(game.getTurnColor() == Color::White);
	EXPECT_TRUE(hasPiece(game, 0, 3, PieceType::pawn, Color::White));
	EXPECT_TRUE(hasPiece(game, 1, 3, PieceType::pawn, Color::Black));
	EXPECT_TRUE(game.isValidMove(0, 3, 1, 2));
}

TEST(Game_EnPassant_ExpiresAfterNonCapture_AndUndoRestoresAvailability) {
	Game game(true);
	game.start();
	expand(game);

	game.playMove(0, 4, 0, 3);
	expand(game);
	game.playMove(1, 1, 1, 3);
	expand(game);
	EXPECT_TRUE(game.getTurnColor() == Color::White);
	EXPECT_TRUE(game.isValidMove(0, 3, 1, 2));

	// White makes a different move instead of capturing en passant.
	EXPECT_TRUE(game.isValidMove(4, 4, 4, 3));
	game.playMove(4, 4, 4, 3);
	expand(game);

	// Black plays a move; after this, en passant should no longer be available.
	EXPECT_TRUE(game.getTurnColor() == Color::Black);
	EXPECT_TRUE(game.isValidMove(0, 1, 0, 2));
	game.playMove(0, 1, 0, 2);
	expand(game);

	EXPECT_TRUE(game.getTurnColor() == Color::White);
	EXPECT_FALSE(game.isValidMove(0, 3, 1, 2));

	// Undo back to right after black's double move should restore en passant availability.
	game.undoLastMove(); // undo black move
	game.undoLastMove(); // undo white non-capture move
	expand(game);
	EXPECT_TRUE(game.getTurnColor() == Color::White);
	EXPECT_TRUE(game.isValidMove(0, 3, 1, 2));
}

TEST(Game_Promotion_PromotesToQueen_AndUndoRestoresPawn) {
	Board board(false); // empty board
	board.setAt(4, 5, PieceOnBoard(PieceType::king, Color::White));
	board.setAt(4, 0, PieceOnBoard(PieceType::king, Color::Black));
	board.setAt(0, 1, PieceOnBoard(PieceType::pawn, Color::White));

	Game game(board);
	game.start();
	expand(game);

	EXPECT_TRUE(game.getTurnColor() == Color::White);
	EXPECT_TRUE(game.isValidMove(0, 1, 0, 0));
	game.playMove(0, 1, 0, 0);
	expand(game);

	EXPECT_TRUE(hasPiece(game, 0, 0, PieceType::queen, Color::White));
	EXPECT_FALSE(game.hasPieceAt(0, 1));

	game.undoLastMove();
	expand(game);
	EXPECT_TRUE(game.getTurnColor() == Color::White);
	EXPECT_TRUE(hasPiece(game, 0, 1, PieceType::pawn, Color::White));
	EXPECT_FALSE(game.hasPieceAt(0, 0));
}

TEST(Game_MoveInvalidIfItLeavesOwnKingInCheck) {
	Board board(false); // empty board
	board.setAt(1, 5, PieceOnBoard(PieceType::king, Color::White));
	board.setAt(1, 4, PieceOnBoard(PieceType::rook, Color::White)); // currently blocks the file
	board.setAt(1, 0, PieceOnBoard(PieceType::rook, Color::Black)); // would give check if unblocked
	board.setAt(4, 0, PieceOnBoard(PieceType::king, Color::Black));

	Game game(board);
	game.start();
	expand(game);

	// Moving the blocking rook away would expose the white king to check.
	EXPECT_FALSE(game.isValidMove(1, 4, 0, 4));

	// But moving it while still blocking the file should be allowed.
	EXPECT_TRUE(game.isValidMove(1, 4, 1, 3));
}

TEST(Game_PawnDiagonalCaptureToPrePromotionRow_DoesNotCrash) {
	Board board(false); // empty board
	board.setAt(4, 5, PieceOnBoard(PieceType::king, Color::White));
	board.setAt(4, 0, PieceOnBoard(PieceType::king, Color::Black));

	// White pawn can capture diagonally from row 2 to row 1.
	board.setAt(2, 2, PieceOnBoard(PieceType::pawn, Color::White));
	board.setAt(1, 1, PieceOnBoard(PieceType::pawn, Color::Black));

	Game game(board);
	game.start();

	// Regression: expand used to throw "No special move found..." here.
	expand(game);
	EXPECT_TRUE(game.isValidMove(2, 2, 1, 1));
}

TEST(Game_DefaultBoard_PawnCapturesOntoRow1_DoesNotBreakNextExpand) {
	Game game(true); // default 5x6
	game.start();
	expand(game);

	// Move a white pawn down to row 2.
	EXPECT_TRUE(game.isValidMove(0, 4, 0, 3));
	game.playMove(0, 4, 0, 3);
	expand(game);

	// Black makes a quiet move.
	EXPECT_TRUE(game.isValidMove(4, 1, 4, 2));
	game.playMove(4, 1, 4, 2);
	expand(game);

	EXPECT_TRUE(game.isValidMove(0, 3, 0, 2));
	game.playMove(0, 3, 0, 2);
	expand(game);

	EXPECT_TRUE(game.isValidMove(4, 2, 4, 3));
	game.playMove(4, 2, 4, 3);
	expand(game);

	// Now capture a black pawn on row 1 (default starting pawn row).
	EXPECT_TRUE(game.isValidMove(0, 2, 1, 1));
	game.playMove(0, 2, 1, 1);

	// Regression: expanding the next turn used to throw "No special move found...".
	expand(game);

	// Advance one more full move so we also exercise generating promotion moves on White's next turn.
	EXPECT_TRUE(game.isValidMove(3, 1, 3, 2));
	game.playMove(3, 1, 3, 2);
	expand(game);
}

TEST(Game_DefaultBoard_PawnCapturesOntoRow4_DoesNotBreakNextExpand) {
	Board board(false); // empty board
	board.setAt(4, 5, PieceOnBoard(PieceType::king, Color::White));
	board.setAt(4, 0, PieceOnBoard(PieceType::king, Color::Black));

	// Set up a black pawn ready to capture onto row 4.
	board.setAt(1, 3, PieceOnBoard(PieceType::pawn, Color::Black));
	board.setAt(0, 4, PieceOnBoard(PieceType::pawn, Color::White));

	Game game(board);
	game.start();
	expand(game);

	// White plays a quiet king move to pass the turn.
	EXPECT_TRUE(game.isValidMove(4, 5, 3, 5));
	game.playMove(4, 5, 3, 5);
	expand(game);

	// Black captures onto row 4.
	EXPECT_TRUE(game.isValidMove(1, 3, 0, 4));
	game.playMove(1, 3, 0, 4);

	// Regression: expanding the next turn used to throw "No special move found...".
	expand(game);
}

int main() {
	int failed = 0;
	for(const auto& test : registry()) {
		try {
			test.fn();
			std::cout << "[PASS] " << test.name << "\n";
		} catch(const std::exception& ex) {
			failed++;
			std::cout << "[FAIL] " << test.name << ": " << ex.what() << "\n";
		} catch(...) {
			failed++;
			std::cout << "[FAIL] " << test.name << ": unknown exception\n";
		}
	}
	if(failed != 0) {
		std::cout << failed << " test(s) failed.\n";
		return 1;
	}
	return 0;
}

