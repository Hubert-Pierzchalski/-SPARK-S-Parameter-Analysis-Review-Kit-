"""Main desktop window for SPARK, implemented with Tkinter."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from typing import Iterable

import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
import numpy as np

from spark import __version__
from spark.analysis.bandwidth import SMOOTH_POINTS, bandwidth_crossing, bandwidth_model_fit
from spark.analysis.fitting import MODELS, evaluate, fit_curve
from spark.analysis.s21 import REFERENCE_POINTS
from spark.gui.models import MeasurementEntry, refresh_entries_metadata
from spark.gui.plotting import (
    plot_complex_plane,
    plot_frequency_quantity,
    plot_s21,
    plot_smith_chart,
)
from spark.io.vna_loader import Measurement, VnaLoadError, load_vna_file


_SUPPORTED_EXTENSIONS = {".csv", ".txt"}
_COLUMNS = ("plot", "label", "current", "temp", "group", "prefix", "suffix")
_COLUMN_TITLES = {
    "plot": "Plot",
    "label": "Label",
    "current": "Current [mA]",
    "temp": "Temp [°C]",
    "group": "Group",
    "prefix": "Prefix",
    "suffix": "Suffix",
}


class MainWindow:
    """Primary SPARK application window."""

    def __init__(self, root: tk.Tk | None = None) -> None:
        self.root = root or tk.Tk()
        self.root.title(f"SPARK v{__version__} — S-Parameter Analysis & Review Kit")
        self.root.geometry("1280x820")
        self.root.minsize(900, 600)

        self._entries: list[MeasurementEntry] = []
        self._loaded_paths: set[Path] = set()
        self._last_dir = str(Path.cwd())
        self._batch_loaded = 0
        self._batch_failed = 0
        self._load_thread: Thread | None = None
        self._load_cancel = Event()
        self._load_queue: Queue[tuple] = Queue()
        self._poll_job: str | None = None
        self._editing_item: str | None = None

        self._quantity_var = tk.StringVar(value="s11")
        self._view_var = tk.StringVar(value="re_im")
        self._z0_var = tk.StringVar(value="50.0")
        self._xscale_var = tk.StringVar(value="linear")
        self._yscale_var = tk.StringVar(value="linear")
        self._include_suffix_var = tk.BooleanVar(value=False)
        self._s21_normalize_var = tk.BooleanVar(value=False)
        self._fit_model_var = tk.StringVar(value="Linear")
        self._fit_allowed = False  # True when the plot shows y versus x (not Smith / complex)
        self._results: list[list[str]] = []  # header row + data rows shown in Results

        self._build_menu()
        self._build_ui()
        self._redraw_plot()
        self.log_message("Ready. Use File → Open Files… or Open Folder… to load VNA sweeps.")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_menu(self) -> None:
        menu_bar = tk.Menu(self.root)

        file_menu = tk.Menu(menu_bar, tearoff=False)
        file_menu.add_command(label="Open Files…", accelerator="Ctrl+O", command=self.open_files_dialog)
        file_menu.add_command(
            label="Open Folder…", accelerator="Ctrl+Shift+O", command=self.open_folder_dialog
        )
        file_menu.add_separator()
        file_menu.add_command(label="Clear All", command=self.clear_all_measurements)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", accelerator="Ctrl+Q", command=self._on_close)
        menu_bar.add_cascade(label="File", menu=file_menu)

        view_menu = tk.Menu(menu_bar, tearoff=False)
        view_menu.add_command(label="Reset Plot Zoom", command=self._reset_zoom)
        menu_bar.add_cascade(label="View", menu=view_menu)

        help_menu = tk.Menu(menu_bar, tearoff=False)
        help_menu.add_command(label="About SPARK", command=self._show_about)
        menu_bar.add_cascade(label="Help", menu=help_menu)

        self.root.config(menu=menu_bar)
        self.root.bind_all("<Control-o>", lambda _event: self.open_files_dialog())
        self.root.bind_all("<Control-Shift-O>", lambda _event: self.open_folder_dialog())
        self.root.bind_all("<Control-q>", lambda _event: self._on_close())

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=6)
        outer.pack(fill=tk.BOTH, expand=True)

        main_pane = ttk.Panedwindow(outer, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True)

        # Left: measurement table and file controls.
        left = ttk.Frame(main_pane, padding=(0, 0, 5, 0))
        main_pane.add(left, weight=1)

        button_row = ttk.Frame(left)
        button_row.pack(fill=tk.X, pady=(0, 5))
        self._btn_open_files = ttk.Button(
            button_row, text="Open Files…", command=self.open_files_dialog
        )
        self._btn_open_files.pack(side=tk.LEFT, padx=(0, 3))

        self._btn_open_folder = ttk.Button(
            button_row, text="Open Folder…", command=self.open_folder_dialog
        )
        self._btn_open_folder.pack(side=tk.LEFT, padx=(0, 3))

        for label, command in (
            ("All", lambda: self._set_all_visible(True)),
            ("None", lambda: self._set_all_visible(False)),
            ("Remove", self._remove_selected_rows),
        ):
            ttk.Button(button_row, text=label, command=command).pack(side=tk.LEFT, padx=(0, 3))

        ttk.Checkbutton(
            left,
            text="Include suffix in group",
            variable=self._include_suffix_var,
            command=self._on_include_suffix_toggled,
        ).pack(anchor=tk.W, pady=(0, 5))

        self._dup_notice_label = ttk.Label(left, text="", wraplength=420)
        self._dup_notice_label.pack(fill=tk.X, pady=(0, 5))

        table_frame = ttk.Frame(left)
        table_frame.pack(fill=tk.BOTH, expand=True)
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)
        self._file_table = ttk.Treeview(
            table_frame, columns=_COLUMNS, show="headings", selectmode="extended"
        )
        for col in _COLUMNS:
            self._file_table.heading(col, text=_COLUMN_TITLES[col])
            width = {
                "plot": 48, "label": 180, "current": 85, "temp": 75,
                "group": 110, "prefix": 100, "suffix": 100,
            }[col]
            self._file_table.column(col, width=width, minwidth=40, stretch=(col == "label"))
        self._file_table.column("plot", anchor=tk.CENTER, stretch=False)
        self._file_table.bind("<Double-1>", self._on_table_double_click)
        self._file_table.bind("<space>", self._toggle_selected_visibility)

        table_scroll_y = ttk.Scrollbar(
            table_frame, orient=tk.VERTICAL, command=self._file_table.yview
        )
        table_scroll_x = ttk.Scrollbar(
            table_frame, orient=tk.HORIZONTAL, command=self._file_table.xview
        )
        self._file_table.configure(
            yscrollcommand=table_scroll_y.set,
            xscrollcommand=table_scroll_x.set,
        )
        self._file_table.grid(row=0, column=0, sticky="nsew")
        table_scroll_y.grid(row=0, column=1, sticky="ns")
        table_scroll_x.grid(row=1, column=0, sticky="ew")

        # Right: plot above a bottom log/legend area.
        right = ttk.Panedwindow(main_pane, orient=tk.VERTICAL)
        main_pane.add(right, weight=2)

        plot_container = ttk.Frame(right, padding=(5, 0, 0, 3))
        right.add(plot_container, weight=4)

        controls = ttk.Frame(plot_container)
        controls.pack(fill=tk.X, pady=(0, 4))

        self._add_combo(controls, "Quantity:", self._quantity_var, [
            ("S11", "s11"), ("Impedance Z", "z"), ("Admittance Y", "y"), ("S21 (dB)", "s21")
        ], self._on_plot_option_changed)
        self._add_combo(controls, "View:", self._view_var, [
            ("Re & Im vs f", "re_im"), ("Magnitude vs f", "mag"),
            ("Real vs f", "re"), ("Imaginary vs f", "im"),
            ("Complex plane", "complex"), ("Smith chart (S11)", "smith")
        ], self._on_plot_option_changed)

        ttk.Label(controls, text="Z0 [Ω]:").pack(side=tk.LEFT, padx=(8, 2))
        z0_spin = ttk.Spinbox(
            controls, from_=0.01, to=10000.0, increment=5.0,
            textvariable=self._z0_var, width=9, command=self._on_plot_option_changed
        )
        z0_spin.pack(side=tk.LEFT)
        z0_spin.bind("<Return>", self._on_plot_option_changed)
        z0_spin.bind("<FocusOut>", self._on_plot_option_changed)

        self._add_combo(controls, "X scale:", self._xscale_var, [
            ("Linear", "linear"), ("Log", "log")
        ], self._on_plot_option_changed)
        self._add_combo(controls, "Y scale:", self._yscale_var, [
            ("Linear", "linear"), ("Log", "log")
        ], self._on_plot_option_changed)
        ttk.Checkbutton(
            controls, text="Normalise S21", variable=self._s21_normalize_var,
            command=self._on_plot_option_changed,
        ).pack(side=tk.LEFT, padx=(8, 0))

        # Story 9 (bandwidth) and Story 10 (curve fit) controls.
        analysis = ttk.Frame(plot_container)
        analysis.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(analysis, text="−3 dB bandwidth (A & B)",
                   command=self._compute_bandwidth).pack(side=tk.LEFT, padx=(8, 0))
        self._add_combo(analysis, "Fit:", self._fit_model_var,
                        [(name, name) for name in MODELS], lambda: None)
        ttk.Button(analysis, text="Fit visible range",
                   command=self._fit_visible_range).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Button(analysis, text="Clear fits",
                   command=self._redraw_plot).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Button(analysis, text="Save results…",
                   command=self._save_results).pack(side=tk.LEFT, padx=(4, 0))

        self._figure = Figure(figsize=(7.5, 5.2), dpi=100)
        self._axes = self._figure.add_subplot(111)
        self._canvas = FigureCanvasTkAgg(self._figure, master=plot_container)
        self._toolbar_frame = ttk.Frame(plot_container)
        self._toolbar_frame.pack(fill=tk.X)
        self._toolbar = NavigationToolbar2Tk(self._canvas, self._toolbar_frame, pack_toolbar=False)
        self._toolbar.update()
        self._toolbar.pack(side=tk.LEFT, fill=tk.X)
        self._canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        bottom = ttk.Panedwindow(right, orient=tk.HORIZONTAL)
        right.add(bottom, weight=1)

        log_frame = ttk.Frame(bottom, padding=(5, 3, 3, 0))
        bottom.add(log_frame, weight=3)
        ttk.Label(log_frame, text="Message Log:").pack(anchor=tk.W)
        log_text_frame = ttk.Frame(log_frame)
        log_text_frame.pack(fill=tk.BOTH, expand=True)
        self._log_box = tk.Text(log_text_frame, height=7, wrap=tk.WORD, state=tk.DISABLED)
        log_scroll = ttk.Scrollbar(log_text_frame, orient=tk.VERTICAL, command=self._log_box.yview)
        self._log_box.configure(yscrollcommand=log_scroll.set)
        self._log_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        results_frame = ttk.Frame(bottom, padding=(3, 3, 3, 0))
        bottom.add(results_frame, weight=3)
        ttk.Label(results_frame, text="Results:").pack(anchor=tk.W)
        results_text_frame = ttk.Frame(results_frame)
        results_text_frame.pack(fill=tk.BOTH, expand=True)
        results_text_frame.rowconfigure(0, weight=1)
        results_text_frame.columnconfigure(0, weight=1)
        self._results_box = tk.Text(results_text_frame, height=7, wrap=tk.NONE, state=tk.DISABLED)
        results_scroll_y = ttk.Scrollbar(
            results_text_frame, orient=tk.VERTICAL, command=self._results_box.yview
        )
        results_scroll_x = ttk.Scrollbar(
            results_text_frame, orient=tk.HORIZONTAL, command=self._results_box.xview
        )
        self._results_box.configure(
            yscrollcommand=results_scroll_y.set, xscrollcommand=results_scroll_x.set
        )
        self._results_box.grid(row=0, column=0, sticky="nsew")
        results_scroll_y.grid(row=0, column=1, sticky="ns")
        results_scroll_x.grid(row=1, column=0, sticky="ew")

        legend_frame = ttk.Frame(bottom, padding=(3, 3, 5, 0))
        bottom.add(legend_frame, weight=1)
        ttk.Label(legend_frame, text="Legend:").pack(anchor=tk.W)
        legend_canvas_frame = ttk.Frame(legend_frame)
        legend_canvas_frame.pack(fill=tk.BOTH, expand=True)
        legend_canvas_frame.rowconfigure(0, weight=1)
        legend_canvas_frame.columnconfigure(0, weight=1)
        self._legend_canvas = tk.Canvas(
            legend_canvas_frame, highlightthickness=0, width=220
        )
        legend_scroll = ttk.Scrollbar(
            legend_canvas_frame, orient=tk.VERTICAL, command=self._legend_canvas.yview
        )
        self._legend_canvas.configure(yscrollcommand=legend_scroll.set)
        self._legend_canvas.grid(row=0, column=0, sticky="nsew")
        legend_scroll.grid(row=0, column=1, sticky="ns")
        self._legend_inner = ttk.Frame(self._legend_canvas)
        self._legend_canvas.bind("<Enter>", self._bind_legend_mousewheel)
        self._legend_canvas.bind("<Leave>", self._unbind_legend_mousewheel)
        self._legend_inner.bind("<Enter>", self._bind_legend_mousewheel)
        self._legend_inner.bind("<Leave>", self._unbind_legend_mousewheel)
        self._legend_window = self._legend_canvas.create_window(
            (0, 0), window=self._legend_inner, anchor="nw"
        )
        self._legend_inner.bind("<Configure>", self._on_legend_configure)
        self._legend_canvas.bind("<Configure>", self._on_legend_canvas_configure)

        status = ttk.Frame(outer)
        status.pack(fill=tk.X, pady=(5, 0))
        self._status_var = tk.StringVar(value="Ready")
        ttk.Label(status, textvariable=self._status_var).pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._progress_bar = ttk.Progressbar(status, mode="determinate", length=220)
        self._progress_bar.pack(side=tk.RIGHT)
        self._progress_bar.pack_forget()

    @staticmethod
    def _add_combo(
        parent: ttk.Frame,
        label: str,
        variable: tk.StringVar,
        choices: list[tuple[str, str]],
        callback,
    ) -> None:
        ttk.Label(parent, text=label).pack(side=tk.LEFT, padx=(8, 2))
        combo = ttk.Combobox(
            parent, textvariable=variable, values=[value for _name, value in choices],
            state="readonly", width=16
        )
        # Display labels while retaining the selected data value.
        display_to_value = {name: value for name, value in choices}
        value_to_display = {value: name for name, value in choices}
        combo.configure(values=list(display_to_value))
        variable.set(value_to_display.get(variable.get(), choices[0][0]))
        combo.bind("<<ComboboxSelected>>", lambda _event: callback())
        combo.pack(side=tk.LEFT)

    def log_message(self, message: str, *, level: str = "INFO") -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self._log_box.configure(state=tk.NORMAL)
        self._log_box.insert(tk.END, f"[{stamp}] [{level}] {message}\n")
        self._log_box.see(tk.END)
        # Keep the most recent 1000 lines.
        line_count = int(self._log_box.index("end-1c").split(".")[0])
        if line_count > 1000:
            self._log_box.delete("1.0", f"{line_count - 1000 + 1}.0")
        self._log_box.configure(state=tk.DISABLED)

    # ------------------------------------------------------------------
    # File loading
    # ------------------------------------------------------------------
    def open_files_dialog(self) -> None:
        paths = filedialog.askopenfilenames(
            parent=self.root,
            title="Open VNA Measurement Files",
            initialdir=self._last_dir,
            filetypes=[("VNA Files", "*.csv *.txt"), ("All Files", "*.*")],
        )
        if not paths:
            return
        self._last_dir = str(Path(paths[0]).parent)
        self.load_paths([Path(path) for path in paths])

    def open_folder_dialog(self) -> None:
        folder = filedialog.askdirectory(
            parent=self.root, title="Open Measurement Folder", initialdir=self._last_dir
        )
        if not folder:
            return
        self._last_dir = folder
        folder_path = Path(folder)
        try:
            has_subdirs = any(path.is_dir() for path in folder_path.iterdir())
        except OSError as exc:
            messagebox.showerror("Folder Error", str(exc), parent=self.root)
            return

        recursive = False
        if has_subdirs:
            answer = messagebox.askyesnocancel(
                "Include Subfolders?",
                "This folder contains subfolders. Include files from subfolders as well?",
                parent=self.root,
            )
            if answer is None:
                return
            recursive = answer

        pattern = "**/*" if recursive else "*"
        try:
            files = sorted(
                path for path in folder_path.glob(pattern)
                if path.is_file() and path.suffix.lower() in _SUPPORTED_EXTENSIONS
            )
        except OSError as exc:
            messagebox.showerror("Folder Error", str(exc), parent=self.root)
            return
        if not files:
            self.log_message(f"No .csv or .txt files found in '{folder_path}'.", level="WARN")
            return
        self.load_paths(files)

    def load_paths(self, paths: Iterable[Path]) -> None:
        if self._load_thread is not None and self._load_thread.is_alive():
            self.log_message("A file load is already in progress; please wait until it finishes.", level="WARN")
            return

        unique_paths: list[Path] = []
        for raw_path in paths:
            resolved = raw_path.resolve()
            if resolved in self._loaded_paths:
                self.log_message(f"Skipped '{raw_path.name}': already loaded.", level="WARN")
                continue
            unique_paths.append(raw_path)
        if not unique_paths:
            return

        self._batch_loaded = 0
        self._batch_failed = 0
        self._load_cancel = Event()
        self._progress_bar.configure(maximum=len(unique_paths), value=0)
        self._progress_bar.pack(side=tk.RIGHT)
        self._status_var.set(f"Loading {len(unique_paths)} file(s)…")
        self._btn_open_files.configure(state=tk.DISABLED)
        self._btn_open_folder.configure(state=tk.DISABLED)

        def worker() -> None:
            total = len(unique_paths)
            for index, path in enumerate(unique_paths, start=1):
                if self._load_cancel.is_set():
                    break
                try:
                    measurement = load_vna_file(path)
                    self._load_queue.put(("loaded", measurement))
                except VnaLoadError as exc:
                    self._load_queue.put(("failed", str(path), str(exc)))
                except Exception as exc:
                    self._load_queue.put(("failed", str(path), f"{path.name}: unexpected error ({exc})."))
                self._load_queue.put(("progress", index, total))
            self._load_queue.put(("finished",))

        self._load_thread = Thread(target=worker, name="spark-file-loader", daemon=True)
        self._load_thread.start()
        self._poll_load_queue()

    def _poll_load_queue(self) -> None:
        try:
            while True:
                message = self._load_queue.get_nowait()
                kind = message[0]
                if kind == "loaded":
                    self._on_file_loaded(message[1])
                elif kind == "failed":
                    self._on_file_failed(message[1], message[2])
                elif kind == "progress":
                    self._progress_bar.configure(value=message[1])
                    self._status_var.set(f"Loading files ({message[1]}/{message[2]})…")
                elif kind == "finished":
                    self._on_load_finished()
                    return
        except Empty:
            pass
        self._poll_job = self.root.after(75, self._poll_load_queue)

    def _on_file_loaded(self, measurement: Measurement) -> None:
        resolved = measurement.source_path.resolve()
        if resolved in self._loaded_paths:
            return
        self._loaded_paths.add(resolved)
        entry = MeasurementEntry.from_measurement(
            measurement, include_suffix_in_group=self._include_suffix_var.get()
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
        self._load_thread = None
        self._btn_open_files.configure(state=tk.NORMAL)
        self._btn_open_folder.configure(state=tk.NORMAL)
        self._progress_bar.pack_forget()
        self._refresh_metadata_and_table()
        self._redraw_plot()
        summary = f"Loaded {self._batch_loaded} file(s)"
        if self._batch_failed:
            summary += f", {self._batch_failed} failed"
        summary += "."
        self.log_message(summary)
        self._status_var.set(summary)

    # ------------------------------------------------------------------
    # Measurement table and metadata
    # ------------------------------------------------------------------
    def _refresh_metadata_and_table(self) -> None:
        dup_count = refresh_entries_metadata(
            self._entries, include_suffix_in_group=self._include_suffix_var.get()
        )
        if dup_count > 0:
            self._dup_notice_label.configure(
                text=f"{dup_count} loaded files share (group, current, temperature) with "
                "different suffixes; all are kept separate and labeled with [suffix]."
            )
        else:
            self._dup_notice_label.configure(text="")
        self._populate_table()

    def _populate_table(self) -> None:
        for item in self._file_table.get_children():
            self._file_table.delete(item)
        for index, entry in enumerate(self._entries):
            measurement = entry.measurement
            values = (
                "☑" if entry.visible else "☐",
                entry.label,
                "" if entry.current_ma is None else f"{entry.current_ma:g}",
                "" if entry.temp_c is None else f"{entry.temp_c:g}",
                entry.group,
                measurement.prefix,
                measurement.suffix,
            )
            self._file_table.insert("", tk.END, iid=str(index), values=values)

    def _on_table_double_click(self, event: tk.Event) -> None:
        item_id = self._file_table.identify_row(event.y)
        column_id = self._file_table.identify_column(event.x)
        if not item_id or not column_id:
            return
        row = int(item_id)
        column = int(column_id[1:]) - 1
        if not (0 <= row < len(self._entries)):
            return
        if column == 0:
            self._entries[row].visible = not self._entries[row].visible
            self._populate_table()
            self._redraw_plot()
        elif column in (1, 2, 3, 4):
            self._edit_table_value(row, column)

    def _edit_table_value(self, row: int, column: int) -> None:
        entry = self._entries[row]
        fields = {
            1: ("Edit Label", "Label:", entry.label),
            2: ("Edit Current", "Current [mA]:", "" if entry.current_ma is None else str(entry.current_ma)),
            3: ("Edit Temperature", "Temperature [°C]:", "" if entry.temp_c is None else str(entry.temp_c)),
            4: ("Edit Group", "Group:", entry.group),
        }
        title, prompt, initial = fields[column]
        value = simpledialog.askstring(title, prompt, initialvalue=initial, parent=self.root)
        if value is None:
            return
        value = value.strip()
        try:
            if column == 1:
                if value:
                    entry.label = value
                    entry.custom_label = True
                else:
                    entry.custom_label = False
                    self._refresh_metadata_and_table()
            elif column == 2:
                entry.current_ma = None if not value else float(value)
                self._refresh_metadata_and_table()
            elif column == 3:
                entry.temp_c = None if not value else float(value)
                self._refresh_metadata_and_table()
            elif column == 4:
                entry.group = value
                entry.custom_group = True
                self._refresh_metadata_and_table()
        except ValueError:
            messagebox.showwarning("Invalid value", f"'{value}' is not a valid number.", parent=self.root)
            return
        self._populate_table()
        self._redraw_plot()

    def _toggle_selected_visibility(self, _event: tk.Event | None = None) -> str:
        selected = self._file_table.selection()
        for item_id in selected:
            row = int(item_id)
            self._entries[row].visible = not self._entries[row].visible
        self._populate_table()
        self._redraw_plot()
        return "break"

    def _on_include_suffix_toggled(self) -> None:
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
        rows = sorted((int(item) for item in self._file_table.selection()), reverse=True)
        if not rows:
            return
        for row in rows:
            removed = self._entries.pop(row)
            self._loaded_paths.discard(removed.measurement.source_path.resolve())
        self._refresh_metadata_and_table()
        self._redraw_plot()
        self.log_message(f"Removed {len(rows)} measurement(s).")

    def clear_all_measurements(self) -> None:
        self._entries.clear()
        self._loaded_paths.clear()
        self._refresh_metadata_and_table()
        self._redraw_plot()
        self.log_message("Cleared all loaded measurements.")

    # ------------------------------------------------------------------
    # Plot and legend
    # ------------------------------------------------------------------
    def _on_plot_option_changed(self, _event: tk.Event | None = None) -> None:
        self._redraw_plot()

    def _redraw_plot(self) -> None:
        visible_entries = [entry for entry in self._entries if entry.visible]
        quantity = {
            "S11": "s11", "Impedance Z": "z", "Admittance Y": "y", "S21 (dB)": "s21"
        }.get(self._quantity_var.get(), "s11")
        view = {
            "Re & Im vs f": "re_im", "Magnitude vs f": "mag",
            "Real vs f": "re", "Imaginary vs f": "im",
            "Complex plane": "complex", "Smith chart (S11)": "smith",
        }.get(self._view_var.get(), "re_im")
        try:
            z0_ohm = float(self._z0_var.get())
            if z0_ohm <= 0:
                raise ValueError
        except ValueError:
            self.log_message("Reference impedance Z0 must be a positive number.", level="WARN")
            self._z0_var.set("50.0")
            z0_ohm = 50.0

        x_scale = self._xscale_var.get().lower()
        y_scale = self._yscale_var.get().lower()
        self._axes.set_aspect("auto")  # undo the Smith chart's square aspect
        self._fit_allowed = quantity == "s21" or view not in ("smith", "complex")
        # S21 has its own plot (View is ignored); the Smith chart always shows S11.
        if quantity == "s21":
            warnings = plot_s21(
                self._axes, visible_entries,
                normalize=self._s21_normalize_var.get(), x_scale=x_scale,
            )
        elif view == "smith":
            warnings = plot_smith_chart(self._axes, visible_entries)
        elif view == "complex":
            warnings = plot_complex_plane(
                self._axes, visible_entries, quantity=quantity, z0_ohm=z0_ohm
            )
        else:
            warnings = plot_frequency_quantity(
                self._axes, visible_entries, quantity=quantity, view=view,
                z0_ohm=z0_ohm, x_scale=x_scale, y_scale=y_scale,
            )
        for warning in warnings:
            self.log_message(warning, level="WARN")
        self._refresh_legend()
        self._figure.tight_layout()
        self._canvas.draw_idle()

    def _refresh_legend(self) -> None:
        for child in self._legend_inner.winfo_children():
            child.destroy()
        handles, labels = self._axes.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            if not label or label.startswith("_"):
                continue
            color = to_hex(handle.get_color())
            row = ttk.Frame(self._legend_inner, padding=(3, 3))
            row.pack(fill=tk.X, anchor=tk.NW)
            swatch = tk.Canvas(row, width=28, height=10, highlightthickness=0)
            swatch.create_line(2, 5, 26, 5, fill=color, width=2)
            swatch.pack(side=tk.LEFT, padx=(0, 6))
            ttk.Label(row, text=label, wraplength=175).pack(
                side=tk.LEFT, fill=tk.X, expand=True
            )
        self._legend_canvas.configure(scrollregion=self._legend_canvas.bbox("all"))

    def _on_legend_configure(self, _event: tk.Event) -> None:
        self._legend_canvas.configure(scrollregion=self._legend_canvas.bbox("all"))

    def _on_legend_canvas_configure(self, event: tk.Event) -> None:
        self._legend_canvas.itemconfigure(self._legend_window, width=event.width)

    def _bind_legend_mousewheel(self, _event: tk.Event) -> None:
        self.root.bind_all("<MouseWheel>", self._on_legend_mousewheel)
        self.root.bind_all("<Button-4>", self._on_legend_mousewheel)
        self.root.bind_all("<Button-5>", self._on_legend_mousewheel)

    def _unbind_legend_mousewheel(self, _event: tk.Event) -> None:
        self.root.unbind_all("<MouseWheel>")
        self.root.unbind_all("<Button-4>")
        self.root.unbind_all("<Button-5>")

    def _on_legend_mousewheel(self, event: tk.Event) -> str:
        if getattr(event, "num", None) == 4:
            direction = -1
        elif getattr(event, "num", None) == 5:
            direction = 1
        else:
            direction = -1 if event.delta > 0 else 1
        self._legend_canvas.yview_scroll(direction, "units")
        return "break"

    # ------------------------------------------------------------------
    # Story 9: -3 dB bandwidth, Story 10: curve fitting, shared Results panel
    # ------------------------------------------------------------------
    def _compute_bandwidth(self) -> None:
        """Method A and Method B side by side for every visible measurement."""
        rows = [["Measurement", "A: crossing [GHz]", "B: model fit [GHz]", "B − A [GHz]",
                 "fr [GHz]", "gamma [1/ns]", "fp [GHz]"]]
        for entry in (e for e in self._entries if e.visible):
            m = entry.measurement
            f_a = bandwidth_crossing(m.freq_hz, m.s21)
            f_b, params = bandwidth_model_fit(m.freq_hz, m.s21)
            no_crossing = ["A"] if np.isnan(f_a) else []
            if params is None:
                self.log_message(f"{entry.label}: Method B fit did not converge.", level="WARN")
            elif np.isnan(f_b):
                no_crossing.append("B")
            if no_crossing:
                self.log_message(
                    f"{entry.label}: no -3 dB crossing inside the measured range "
                    f"(method {' and '.join(no_crossing)}).", level="WARN",
                )
            fitted = params[1:] if params else (np.nan,) * 3
            rows.append([entry.label, *(f"{v:.4g}" for v in (f_a, f_b, f_b - f_a, *fitted))])
        self._show_results(rows)
        self.log_message(
            f"Bandwidth: A = -3 dB crossing of S21 smoothed over {SMOOTH_POINTS} points, "
            f"B = laser model fit; both relative to the mean of the {REFERENCE_POINTS} "
            "lowest-frequency points."
        )

    def _fit_visible_range(self) -> None:
        """Fit the chosen model to every curve inside the visible (zoomed) x-range."""
        if not self._fit_allowed:
            self.log_message("Fitting works on plots versus frequency, not on the "
                             "Smith chart or the complex plane.", level="WARN")
            return
        model = self._fit_model_var.get()
        x_min, x_max = sorted(self._axes.get_xlim())
        x_name = self._axes.get_xlabel().replace("$", "")
        y_name = self._axes.get_ylabel().replace("$", "")
        rows = [["Curve", "Model", "a", "b", "c", "d", "R²", "x from", "x to"]]
        data_lines = [line for line in self._axes.get_lines()
                      if not line.get_label().startswith("_")]
        for line in data_lines:
            x = np.asarray(line.get_xdata(), dtype=float)
            y = np.asarray(line.get_ydata(), dtype=float)
            inside = (x >= x_min) & (x <= x_max)
            try:
                coeffs, r2 = fit_curve(x[inside], y[inside], model)
            except ValueError as exc:
                self.log_message(f"{line.get_label()}: no fit, {exc}.", level="WARN")
                continue
            x_fit = np.sort(x[inside])
            self._axes.plot(x_fit, evaluate(model, coeffs, x_fit), "--", linewidth=2.0,
                            color=line.get_color(), label="_fit", zorder=3)
            cells = [f"{c:.6g}" for c in coeffs] + [""] * (4 - len(coeffs))
            rows.append([line.get_label(), model, *cells, f"{r2:.5f}",
                         f"{x_min:.6g}", f"{x_max:.6g}"])
        self._canvas.draw_idle()
        self._show_results(rows)
        self.log_message(f"Fit {model}: {MODELS[model]}, x = {x_name}, y = {y_name}. "
                         "Zoom in with the toolbar to choose the section to fit.")

    def _show_results(self, rows: list[list[str]]) -> None:
        """Show rows as an aligned table in the Results panel and keep them for saving."""
        self._results = rows
        widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
        text = "\n".join("  ".join(cell.ljust(w) for cell, w in zip(row, widths))
                          for row in rows)
        self._results_box.configure(state=tk.NORMAL)
        self._results_box.delete("1.0", tk.END)
        self._results_box.insert(tk.END, text)
        self._results_box.xview_moveto(0.0)  # always show the first column
        self._results_box.yview_moveto(0.0)
        self._results_box.configure(state=tk.DISABLED)

    def _save_results(self) -> None:
        if len(self._results) < 2:
            messagebox.showinfo("Save results", "There are no results to save yet.",
                                parent=self.root)
            return
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Save results", defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            initialdir=self._last_dir,
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as file:
            csv.writer(file).writerows(self._results)
        self.log_message(f"Results saved to {path}.")

    def _reset_zoom(self) -> None:
        self._toolbar.home()

    def _show_about(self) -> None:
        messagebox.showinfo(
            "About SPARK",
            f"SPARK v{__version__}\n"
            "S-Parameter Analysis & Review Kit for semiconductor laser VNA measurements.",
            parent=self.root,
        )

    def _on_close(self) -> None:
        if self._load_thread is not None and self._load_thread.is_alive():
            self._load_cancel.set()
            self._status_var.set("Stopping file loading…")
            # The worker is daemonised; do not block the GUI shutdown.
        if self._poll_job is not None:
            try:
                self.root.after_cancel(self._poll_job)
            except tk.TclError:
                pass
        self.root.destroy()


def main() -> None:
    """Start the SPARK desktop application."""
    window = MainWindow()
    window.root.mainloop()


if __name__ == "__main__":
    main()
