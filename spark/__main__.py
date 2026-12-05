"""Entry point for ``python -m spark``."""

from __future__ import annotations

import sys
from PySide6.QtWidgets import QApplication

from spark.gui.main_window import MainWindow
from spark.gui.main_window_tkinter import main


# def main(argv: list[str] | None = None) -> int:
#     """Launch the SPARK desktop application."""
#     app = QApplication(sys.argv if argv is None else argv)
#     app.setApplicationName("SPARK")
#     window = MainWindow()
#     window.show()
#     return app.exec()


if __name__ == "__main__":
    main()
    # raise SystemExit(main())
