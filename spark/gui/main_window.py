"""Main desktop window for SPARK."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable

from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)

from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from PySide6.QtCore import QObject, QThread, Qt, Signal
from PySide6.QtGui import QAction, QBrush, QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from spark import __version__
from spark.analysis.s21 import DEFAULT_REFERENCE_POINTS
from spark.gui.models import MeasurementEntry, refresh_entries_metadata
from spark.gui.plotting import (
    plot_complex_plane,
    plot_frequency_quantity,
    plot_s21,
    plot_smith_chart,
)
from spark.io.vna_loader import Measurement, VnaLoadError, load_vna_file

_COL_CHECK = 0
_COL_LABEL = 1
_COL_CURRENT = 2
_COL_TEMP = 3
_COL_GROUP = 4
_COL_PREFIX = 5
_COL_SUFFIX = 6

_SUPPORTED_EXTENSIONS = {".csv", ".txt"}


class _FileLoadWorker(QObject):
    """Background worker that reads VNA files off the Qt UI thread."""

    progress = Signal(int, int)
    file_loaded = Signal(object)
    file_failed = Signal(str, str)
    finished = Signal()

    def __init__(self, paths: list[Path]) -> None:
        super().__init__()
        self._paths = paths
        self._cancelled = False

    def cancel(self) -> None:
        """Request early stop between files."""
        self._cancelled = True

    def run(self) -> None:
        """Load each file sequentially and report progress/results."""
        total = len(self._paths)
        for index, path in enumerate(self._paths, start=1):
            if self._cancelled:
                break
            try:
                measurement = load_vna_file(path)
                self.file_loaded.emit(measurement)
            except VnaLoadError as exc:
                self.file_failed.emit(str(path), str(exc))
            except Exception as exc:  # Defensive catch so GUI never crashes.
                self.file_failed.emit(
                    str(path),
                    f"{path.name}: unexpected error ({exc}).",
                )
            self.progress.emit(index, total)
        self.finished.emit()


class MainWindow(QMainWindow):
    """Primary SPARK application window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"SPARK v{__version__} — S-Parameter Analysis & Review Kit")
        self.resize(1280, 820)

        self._entries: list[MeasurementEntry] = []
        self._loaded_paths: set[Path] = set()
        self._populating_table = False
        self._load_thread: QThread | None = None
        self._load_worker: _FileLoadWorker | None = None
        self._last_dir = str(Path.cwd())
        self._batch_loaded = 0
        self._batch_failed = 0

        self._build_menu()
        self._build_ui()
        self._redraw_plot()
        self.log_message("Ready. Use File -> Open Files… or Open Folder… to load VNA sweeps.")

    def _build_menu(self) -> None:
        menu_bar = self.menuBar()

        file_menu = menu_bar.addMenu("&File")
        open_files_action = QAction("Open &Files…", self)
        open_files_action.setShortcut("Ctrl+O")
        open_files_action.triggered.connect(self.open_files_dialog)
        file_menu.addAction(open_files_action)

        open_folder_action = QAction("Open F&older…", self)
        open_folder_action.setShortcut("Ctrl+Shift+O")
        open_folder_action.triggered.connect(self.open_folder_dialog)
        file_menu.addAction(open_folder_action)

        file_menu.addSeparator()
        clear_action = QAction("&Clear All", self)
        clear_action.triggered.connect(self.clear_all_measurements)
        file_menu.addAction(clear_action)

        file_menu.addSeparator()
        exit_action = QAction("E&xit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        view_menu = menu_bar.addMenu("&View")
        reset_zoom_action = QAction("&Reset Plot Zoom", self)
        reset_zoom_action.triggered.connect(self._reset_zoom)
        view_menu.addAction(reset_zoom_action)

        help_menu = menu_bar.addMenu("&Help")
        about_action = QAction("&About SPARK", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(6, 6, 6, 6)

        main_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root_layout.addWidget(main_splitter, stretch=1)

        # Left panel: file list and metadata controls
        left_panel = QWidget(self)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 4, 0)

        btn_row = QHBoxLayout()
        self._btn_open_files = QPushButton("Open Files…", self)
        self._btn_open_files.clicked.connect(self.open_files_dialog)
        self._btn_open_folder = QPushButton("Open Folder…", self)
        self._btn_open_folder.clicked.connect(self.open_folder_dialog)
        self._btn_select_all = QPushButton("All", self)
        self._btn_select_all.clicked.connect(lambda: self._set_all_visible(True))
        self._btn_select_none = QPushButton("None", self)
        self._btn_select_none.clicked.connect(lambda: self._set_all_visible(False))
        self._btn_remove = QPushButton("Remove", self)
        self._btn_remove.clicked.connect(self._remove_selected_rows)

        for btn in (
            self._btn_open_files,
            self._btn_open_folder,
            self._btn_select_all,
            self._btn_select_none,
            self._btn_remove,
        ):
            btn_row.addWidget(btn)
        left_layout.addLayout(btn_row)

        options_row = QHBoxLayout()
        self._chk_include_suffix = QCheckBox("Include suffix in group", self)
        self._chk_include_suffix.toggled.connect(self._on_include_suffix_toggled)
        options_row.addWidget(self._chk_include_suffix)
        options_row.addStretch(1)
        left_layout.addLayout(options_row)

        self._dup_notice_label = QLabel("", self)
        self._dup_notice_label.setWordWrap(True)
        self._dup_notice_label.setStyleSheet(
            "background-color: #fff3cd; color: #664d03; padding: 4px 6px; border-radius: 3px;"
        )
        self._dup_notice_label.setVisible(False)
        left_layout.addWidget(self._dup_notice_label)

        self._file_table = QTableWidget(0, 7, self)
        self._file_table.setHorizontalHeaderLabels(
            ["Plot", "Label", "Current [mA]", "Temp [°C]", "Group", "Prefix", "Suffix"]
        )
        self._file_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._file_table.verticalHeader().setVisible(False)
        header = self._file_table.horizontalHeader()
        header.setSectionResizeMode(_COL_CHECK, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(_COL_LABEL, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(_COL_CURRENT, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(_COL_TEMP, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(_COL_GROUP, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(_COL_PREFIX, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(_COL_SUFFIX, QHeaderView.ResizeMode.ResizeToContents)
        self._file_table.itemChanged.connect(self._on_table_item_changed)
        left_layout.addWidget(self._file_table, stretch=1)

        main_splitter.addWidget(left_panel)

        # Right panel: analysis controls + matplotlib plot + message log
        right_splitter = QSplitter(Qt.Orientation.Vertical, self)

        plot_container = QWidget(self)
        plot_layout = QVBoxLayout(plot_container)
        plot_layout.setContentsMargins(4, 0, 0, 0)

        controls_row = QHBoxLayout()
        controls_row.addWidget(QLabel("Quantity:", self))
        self._combo_quantity = QComboBox(self)
        self._combo_quantity.addItem("S11", "s11")
        self._combo_quantity.addItem("Impedance Z", "z")
        self._combo_quantity.addItem("Admittance Y", "y")
        self._combo_quantity.addItem("S21 (dB)", "s21")
        self._combo_quantity.currentIndexChanged.connect(self._on_quantity_changed)
        controls_row.addWidget(self._combo_quantity)

        controls_row.addSpacing(8)
        controls_row.addWidget(QLabel("View:", self))
        self._combo_view = QComboBox(self)
        self._combo_view.addItem("Re & Im vs f", "re_im")
        self._combo_view.addItem("Magnitude vs f", "mag")
        self._combo_view.addItem("Real vs f", "re")
        self._combo_view.addItem("Imaginary vs f", "im")
        self._combo_view.addItem("Complex plane (Im vs Re)", "complex_plane")
        self._combo_view.addItem("Smith chart (S11)", "smith")
        self._combo_view.currentIndexChanged.connect(self._on_view_changed)
        controls_row.addWidget(self._combo_view)

        controls_row.addSpacing(8)
        controls_row.addWidget(QLabel("Z0 [Ω]:", self))
        self._spin_z0 = QDoubleSpinBox(self)
        self._spin_z0.setDecimals(2)
        self._spin_z0.setRange(0.01, 10000.0)
        self._spin_z0.setSingleStep(5.0)
        self._spin_z0.setValue(50.0)
        self._spin_z0.setToolTip("Reference impedance Z0 in Ohms (must be > 0)")
        self._spin_z0.valueChanged.connect(self._redraw_plot)
        controls_row.addWidget(self._spin_z0)

        controls_row.addSpacing(12)
        controls_row.addWidget(QLabel("X scale:", self))
        self._combo_xscale = QComboBox(self)
        self._combo_xscale.addItem("Linear", "linear")
        self._combo_xscale.addItem("Log", "log")
        self._combo_xscale.currentIndexChanged.connect(self._redraw_plot)
        controls_row.addWidget(self._combo_xscale)

        controls_row.addSpacing(8)
        controls_row.addWidget(QLabel("Y scale:", self))
        self._combo_yscale = QComboBox(self)
        self._combo_yscale.addItem("Linear", "linear")
        self._combo_yscale.addItem("Log", "log")
        self._combo_yscale.currentIndexChanged.connect(self._redraw_plot)
        controls_row.addWidget(self._combo_yscale)

        controls_row.addStretch(1)
        plot_layout.addLayout(controls_row)

        # S21 options (only active while Quantity = "S21 (dB)").
        s21_row = QHBoxLayout()
        self._chk_s21_norm = QCheckBox("Normalise S21 to low-frequency level", self)
        self._chk_s21_norm.toggled.connect(self._redraw_plot)
        s21_row.addWidget(self._chk_s21_norm)
        s21_row.addSpacing(8)
        s21_row.addWidget(QLabel("Reference points N:", self))
        self._spin_s21_points = QSpinBox(self)
        self._spin_s21_points.setRange(1, 1000)
        self._spin_s21_points.setValue(DEFAULT_REFERENCE_POINTS)
        self._spin_s21_points.setToolTip(
            "Number of lowest-frequency points averaged to get the 0 dB reference level"
        )
        self._spin_s21_points.valueChanged.connect(self._redraw_plot)
        s21_row.addWidget(self._spin_s21_points)
        s21_row.addStretch(1)
        plot_layout.addLayout(s21_row)

        self._figure = Figure(figsize=(7.5, 5.2), dpi=100)
        self._axes = self._figure.add_subplot(111)
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._toolbar = NavigationToolbar2QT(self._canvas, self)
        plot_layout.addWidget(self._toolbar)
        plot_layout.addWidget(self._canvas, stretch=1)

        right_splitter.addWidget(plot_container)

        # Bottom section: message log + external legend
        bottom_container = QWidget(self)
        bottom_layout = QHBoxLayout(bottom_container)
        bottom_layout.setContentsMargins(4, 4, 0, 0)

        bottom_splitter = QSplitter(Qt.Orientation.Horizontal, self)

        # Message log
        log_container = QWidget(self)
        log_layout = QVBoxLayout(log_container)
        log_layout.setContentsMargins(0, 0, 0, 0)

        log_layout.addWidget(QLabel("Message Log:", self))

        self._log_box = QPlainTextEdit(self)
        self._log_box.setReadOnly(True)
        self._log_box.setMaximumBlockCount(1000)

        log_layout.addWidget(self._log_box)

        bottom_splitter.addWidget(log_container)

        # External scrollable legend
        legend_container = QWidget(self)
        legend_layout = QVBoxLayout(legend_container)
        legend_layout.setContentsMargins(0, 0, 0, 0)

        legend_layout.addWidget(QLabel("Legend:", self))

        self._legend_scroll = QScrollArea(self)
        self._legend_scroll.setWidgetResizable(True)
        self._legend_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

        self._legend_content = QWidget()
        self._legend_layout = QVBoxLayout(self._legend_content)
        self._legend_layout.setContentsMargins(4, 4, 4, 4)
        self._legend_layout.setSpacing(5)
        self._legend_layout.addStretch(1)

        self._legend_scroll.setWidget(self._legend_content)
        legend_layout.addWidget(self._legend_scroll)

        bottom_splitter.addWidget(legend_container)

        # Initial proportions: log gets more space than legend
        bottom_splitter.setSizes([550, 230])

        bottom_layout.addWidget(bottom_splitter)

        right_splitter.addWidget(bottom_container)
        right_splitter.setSizes([600, 160])

        main_splitter.addWidget(right_splitter)
        main_splitter.setSizes([480, 780])

        self._progress_bar = QProgressBar(self)
        self._progress_bar.setMaximumWidth(220)
        self._progress_bar.setVisible(False)
        self.statusBar().addPermanentWidget(self._progress_bar)

    def log_message(self, message: str, *, level: str = "INFO") -> None:
        """Append a timestamped message to the bottom log panel."""
        stamp = datetime.now().strftime("%H:%M:%S")
        self._log_box.appendPlainText(f"[{stamp}] [{level}] {message}")

    def open_files_dialog(self) -> None:
        """Prompt user to pick one or more VNA files and start loading."""
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Open VNA Measurement Files",
            self._last_dir,
            "VNA Files (*.csv *.txt);;All Files (*)",
        )
        if not paths:
            return
        self._last_dir = str(Path(paths[0]).parent)
        self.load_paths([Path(p) for p in paths])

    def open_folder_dialog(self) -> None:
        """Prompt user for a folder (with optional subfolder recursion) and load files."""
        folder = QFileDialog.getExistingDirectory(
            self,
            "Open Measurement Folder",
            self._last_dir,
        )
        if not folder:
            return
        self._last_dir = folder
        folder_path = Path(folder)

        has_subdirs = any(p.is_dir() for p in folder_path.iterdir())
        recursive = False
        if has_subdirs:
            answer = QMessageBox.question(
                self,
                "Include Subfolders?",
                "This folder contains subfolders. Include files from subfolders as well?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.Cancel:
                return
            recursive = answer == QMessageBox.StandardButton.Yes

        pattern = "**/*" if recursive else "*"
        files = sorted(
            p
            for p in folder_path.glob(pattern)
            if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTENSIONS
        )
        if not files:
            self.log_message(
                f"No .csv or .txt files found in '{folder_path}'.",
                level="WARN",
            )
            return
        self.load_paths(files)

    def load_paths(self, paths: Iterable[Path]) -> None:
        """Load VNA files asynchronously in a worker thread with progress feedback."""
        if self._load_thread is not None and self._load_thread.isRunning():
            self.log_message(
                "A file load is already in progress; please wait until it finishes.",
                level="WARN",
            )
            return

        unique_paths: list[Path] = []
        for raw_path in paths:
            resolved = raw_path.resolve()
            if resolved in self._loaded_paths:
                self.log_message(
                    f"Skipped '{raw_path.name}': already loaded.",
                    level="WARN",
                )
                continue
            unique_paths.append(raw_path)

        if not unique_paths:
            return

        self._batch_loaded = 0
        self._batch_failed = 0
        self._set_loading_ui_state(True, len(unique_paths))

        self._load_thread = QThread(self)
        self._load_worker = _FileLoadWorker(unique_paths)
        self._load_worker.moveToThread(self._load_thread)

        self._load_thread.started.connect(self._load_worker.run)
        self._load_worker.progress.connect(self._on_load_progress)
        self._load_worker.file_loaded.connect(self._on_file_loaded)
        self._load_worker.file_failed.connect(self._on_file_failed)
        self._load_worker.finished.connect(self._on_load_finished)
        self._load_worker.finished.connect(self._load_thread.quit)
        self._load_thread.finished.connect(self._cleanup_load_thread)

        self._load_thread.start()

    def _set_loading_ui_state(self, loading: bool, total: int = 0) -> None:
        self._btn_open_files.setEnabled(not loading)
        self._btn_open_folder.setEnabled(not loading)
        if loading:
            self._progress_bar.setRange(0, max(total, 1))
            self._progress_bar.setValue(0)
            self._progress_bar.setVisible(True)
            self.statusBar().showMessage(f"Loading {total} file(s)…")
        else:
            self._progress_bar.setVisible(False)

    def _on_load_progress(self, current: int, total: int) -> None:
        self._progress_bar.setValue(current)
        self.statusBar().showMessage(f"Loading files ({current}/{total})…")

    def _on_file_loaded(self, measurement: Measurement) -> None:
        resolved = measurement.source_path.resolve()
        if resolved in self._loaded_paths:
            return
        self._loaded_paths.add(resolved)
        entry = MeasurementEntry.from_measurement(
            measurement,
            include_suffix_in_group=self._chk_include_suffix.isChecked(),
        )
        self._entries.append(entry)
        self._batch_loaded += 1

        if not measurement.filename_matched:
            self.log_message(
                f"'{measurement.source_path.name}' did not match '<prefix>_<I>mA_<T>oC.csv'; "
                "loaded anyway — please edit Current, Temp, Group, or Label in the table.",
                level="WARN",
            )

    def _on_file_failed(self, file_path: str, reason: str) -> None:
        self._batch_failed += 1
        self.log_message(f"Failed to load '{Path(file_path).name}': {reason}", level="ERROR")

    def _on_load_finished(self) -> None:
        self._set_loading_ui_state(False)
        self._refresh_metadata_and_table()
        self._redraw_plot()

        summary = f"Loaded {self._batch_loaded} file(s)"
        if self._batch_failed:
            summary += f", {self._batch_failed} failed"
        summary += "."
        self.log_message(summary)
        self.statusBar().showMessage(summary, 5000)

    def _cleanup_load_thread(self) -> None:
        if self._load_worker is not None:
            self._load_worker.deleteLater()
            self._load_worker = None
        if self._load_thread is not None:
            self._load_thread.deleteLater()
            self._load_thread = None

    def _refresh_metadata_and_table(self) -> None:
        dup_count = refresh_entries_metadata(
            self._entries,
            include_suffix_in_group=self._chk_include_suffix.isChecked(),
        )
        if dup_count > 0:
            self._dup_notice_label.setText(
                f"{dup_count} loaded files share (group, current, temperature) with "
                "different suffixes; all are kept separate and labeled with [suffix]."
            )
            self._dup_notice_label.setVisible(True)
        else:
            self._dup_notice_label.setVisible(False)

        self._populate_table()

    def _populate_table(self) -> None:
        self._populating_table = True
        try:
            self._file_table.setRowCount(len(self._entries))
            readonly_bg = QBrush(QColor("#f3f4f6"))

            for row, entry in enumerate(self._entries):
                meas = entry.measurement

                chk_item = QTableWidgetItem()
                chk_item.setFlags(
                    Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
                )
                chk_item.setCheckState(
                    Qt.CheckState.Checked if entry.visible else Qt.CheckState.Unchecked
                )
                self._file_table.setItem(row, _COL_CHECK, chk_item)

                label_item = QTableWidgetItem(entry.label)
                self._file_table.setItem(row, _COL_LABEL, label_item)

                curr_text = (
                    "" if entry.current_ma is None else f"{entry.current_ma:g}"
                )
                curr_item = QTableWidgetItem(curr_text)
                self._file_table.setItem(row, _COL_CURRENT, curr_item)

                temp_text = "" if entry.temp_c is None else f"{entry.temp_c:g}"
                temp_item = QTableWidgetItem(temp_text)
                self._file_table.setItem(row, _COL_TEMP, temp_item)

                group_item = QTableWidgetItem(entry.group)
                self._file_table.setItem(row, _COL_GROUP, group_item)

                prefix_item = QTableWidgetItem(meas.prefix)
                prefix_item.setFlags(
                    prefix_item.flags() & ~Qt.ItemFlag.ItemIsEditable
                )
                prefix_item.setBackground(readonly_bg)
                self._file_table.setItem(row, _COL_PREFIX, prefix_item)

                suffix_item = QTableWidgetItem(meas.suffix)
                suffix_item.setFlags(
                    suffix_item.flags() & ~Qt.ItemFlag.ItemIsEditable
                )
                suffix_item.setBackground(readonly_bg)
                self._file_table.setItem(row, _COL_SUFFIX, suffix_item)
        finally:
            self._populating_table = False

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._populating_table:
            return
        row = item.row()
        col = item.column()
        if not (0 <= row < len(self._entries)):
            return

        entry = self._entries[row]
        if col == _COL_CHECK:
            entry.visible = item.checkState() == Qt.CheckState.Checked
            self._redraw_plot()
            return

        if col == _COL_LABEL:
            new_label = item.text().strip()
            if new_label:
                entry.label = new_label
                entry.custom_label = True
            else:
                entry.custom_label = False
                self._refresh_metadata_and_table()
            self._redraw_plot()
            return

        if col == _COL_CURRENT:
            raw = item.text().strip()
            if not raw:
                entry.current_ma = None
            else:
                try:
                    entry.current_ma = float(raw)
                except ValueError:
                    self.log_message(
                        f"Invalid current '{raw}' in row {row + 1}; reverted.",
                        level="WARN",
                    )
                    self._populate_table()
                    return
            self._refresh_metadata_and_table()
            self._redraw_plot()
            return

        if col == _COL_TEMP:
            raw = item.text().strip()
            if not raw:
                entry.temp_c = None
            else:
                try:
                    entry.temp_c = float(raw)
                except ValueError:
                    self.log_message(
                        f"Invalid temperature '{raw}' in row {row + 1}; reverted.",
                        level="WARN",
                    )
                    self._populate_table()
                    return
            self._refresh_metadata_and_table()
            self._redraw_plot()
            return

        if col == _COL_GROUP:
            entry.group = item.text().strip()
            entry.custom_group = True
            self._refresh_metadata_and_table()
            self._redraw_plot()

    def _on_include_suffix_toggled(self, checked: bool) -> None:
        for entry in self._entries:
            entry.custom_group = False
        self._refresh_metadata_and_table()
        self._redraw_plot()

    def _set_all_visible(self, visible: bool) -> None:
        for entry in self._entries:
            entry.visible = visible
        self._populate_table()
        self._redraw_plot()

    def _remove_selected_rows(self) -> None:
        rows = sorted(
            {idx.row() for idx in self._file_table.selectionModel().selectedRows()},
            reverse=True,
        )
        if not rows:
            return
        for row in rows:
            removed = self._entries.pop(row)
            self._loaded_paths.discard(removed.measurement.source_path.resolve())
        self._refresh_metadata_and_table()
        self._redraw_plot()
        self.log_message(f"Removed {len(rows)} measurement(s).")

    def clear_all_measurements(self) -> None:
        """Remove all loaded measurements and clear the plot."""
        self._entries.clear()
        self._loaded_paths.clear()
        self._refresh_metadata_and_table()
        self._redraw_plot()
        self.log_message("Cleared all loaded measurements.")

    def _set_combo_data(self, combo: QComboBox, data: str) -> None:
        """Select a combobox entry by its data value without triggering its signal."""
        combo.blockSignals(True)
        combo.setCurrentIndex(combo.findData(data))
        combo.blockSignals(False)

    def _on_quantity_changed(self) -> None:
        quantity = self._combo_quantity.currentData()
        view = self._combo_view.currentData()
        if quantity == "s11" and view == "complex_plane":
            self._set_combo_data(self._combo_view, "re_im")
            self.log_message("Switched View to Re & Im vs f for S11.")
        elif quantity in ("z", "y") and view == "smith":
            self._set_combo_data(self._combo_view, "re_im")
            self.log_message("Switched View to Re & Im vs f (the Smith chart shows S11).")
        self._redraw_plot()

    def _on_view_changed(self) -> None:
        quantity = self._combo_quantity.currentData()
        view = self._combo_view.currentData()
        if view == "complex_plane" and quantity == "s11":
            self._set_combo_data(self._combo_quantity, "z")
            self.log_message("Switched Quantity to Impedance Z for Complex plane view.")
        elif view == "smith" and quantity != "s11":
            self._set_combo_data(self._combo_quantity, "s11")
            self.log_message("Switched Quantity to S11 for the Smith chart.")
        self._redraw_plot()

    def _update_control_states(self) -> None:
        """Enable only the controls that matter for the selected quantity."""
        is_s21 = self._combo_quantity.currentData() == "s21"
        self._combo_view.setEnabled(not is_s21)
        self._chk_s21_norm.setEnabled(is_s21)
        self._spin_s21_points.setEnabled(is_s21)

    def _redraw_plot(self) -> None:
        self._update_control_states()
        visible_entries = [e for e in self._entries if e.visible]
        quantity = str(self._combo_quantity.currentData() or "s11")
        view = str(self._combo_view.currentData() or "re_im")
        z0_ohm = float(self._spin_z0.value())
        x_scale = str(self._combo_xscale.currentData() or "linear")
        y_scale = str(self._combo_yscale.currentData() or "linear")

        if quantity == "s21":
            warnings = plot_s21(
                self._axes,
                visible_entries,
                normalize=self._chk_s21_norm.isChecked(),
                n_ref_points=self._spin_s21_points.value(),
                x_scale=x_scale,
                y_scale=y_scale,
            )
        elif view == "smith":
            warnings = plot_smith_chart(self._axes, visible_entries, z0_ohm=z0_ohm)
        elif view == "complex_plane":
            if quantity == "s11":
                quantity = "z"
                self._combo_quantity.blockSignals(True)
                self._combo_quantity.setCurrentIndex(self._combo_quantity.findData("z"))
                self._combo_quantity.blockSignals(False)
            warnings = plot_complex_plane(
                self._axes,
                visible_entries,
                quantity=quantity,
                z0_ohm=z0_ohm,
                x_scale=x_scale,
                y_scale=y_scale,
            )
        else:
            warnings = plot_frequency_quantity(
                self._axes,
                visible_entries,
                quantity=quantity,
                view=view,
                z0_ohm=z0_ohm,
                x_scale=x_scale,
                y_scale=y_scale,
            )
        for msg in warnings:
            self.log_message(msg, level="WARN")

        self._refresh_legend()

        self._figure.tight_layout()
        self._canvas.draw_idle()

    def _refresh_legend(self) -> None:
        """Rebuild the external legend using the current Matplotlib plot."""

        # Remove previous legend entries, preserving the stretch item.
        while self._legend_layout.count():
            item = self._legend_layout.takeAt(0)
            widget = item.widget()

            if widget is not None:
                widget.deleteLater()

        handles, labels = self._axes.get_legend_handles_labels()

        for handle, label in zip(handles, labels):
            if not label or label.startswith("_"):
                continue

            color = handle.get_color()

            # Create one row for each plotted measurement.
            row = QWidget(self._legend_content)
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(2, 2, 2, 2)
            row_layout.setSpacing(8)

            # Coloured line matching Matplotlib.
            color_swatch = QLabel(row)
            color_swatch.setFixedSize(24, 3)


            hex_color = to_hex(color)

            color_swatch.setStyleSheet(
                f"background-color: {hex_color};"
                f"border: none;"
            )

            row_layout.addWidget(color_swatch)

            # Measurement label.
            text_label = QLabel(label, row)
            text_label.setWordWrap(True)
            text_label.setToolTip(label)

            row_layout.addWidget(text_label, stretch=1)

            self._legend_layout.addWidget(row)

        # Keep entries aligned at the top.
        self._legend_layout.addStretch(1)

    def _reset_zoom(self) -> None:
        self._toolbar.home()

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "About SPARK",
            f"SPARK v{__version__}\n"
            "S-Parameter Analysis & Review Kit for semiconductor laser VNA measurements.",
        )

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if self._load_thread is not None and self._load_thread.isRunning():
            if self._load_worker is not None:
                self._load_worker.cancel()
            self._load_thread.quit()
            self._load_thread.wait(3000)
        super().closeEvent(event)
