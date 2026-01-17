from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from .game_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    window = MainWindow()
    # Run initial mode selection before showing the main window.
    # If the user cancels out of the initial dialog (without starting
    # a game or the training UI), exit immediately instead of showing
    # an empty main window.
    window._show_mode_selection()
    if window._game is None and window._training_widget is None:
        return 0

    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
