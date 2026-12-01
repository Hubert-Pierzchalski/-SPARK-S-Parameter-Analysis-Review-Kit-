"""Tests for pure analysis helpers, GUI metadata models, and offscreen MainWindow."""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pytest

from spark.analysis.s11 import has_non_positive, hz_to_ghz, s11_view_arrays
from spark.gui.models import MeasurementEntry, refresh_entries_metadata
from spark.io.vna_loader import load_vna_file


def _write_sample_csv(path: Path, *, s11_re: float = 0.5, s11_im: float = -0.2) -> None:
    path.write_text(
        "BEGIN CH1_DATA\n"
        "Freq(Hz),S11(REAL),S11(IMAG),S21(REAL),S21(IMAG)\n"
        f"20000000,{s11_re},{s11_im},0.1,0.0\n"
        f"1000000000,{s11_re * 0.5},{s11_im * 1.5},0.2,0.0\n"
        "END\n",
        encoding="utf-8",
    )


def test_s11_pure_helpers() -> None:
    freq_ghz = hz_to_ghz(np.array([20e6, 40e9]))
    assert freq_ghz == pytest.approx([0.02, 40.0])

    s11 = np.array([0.6 - 0.8j, -0.3 + 0.4j])
    re_im = s11_view_arrays(s11, "re_im")
    assert set(re_im) == {"Re", "Im"}
    assert re_im["Re"] == pytest.approx([0.6, -0.3])
    assert re_im["Im"] == pytest.approx([-0.8, 0.4])

    mag = s11_view_arrays(s11, "mag")
    assert mag["Mag"] == pytest.approx([1.0, 0.5])
    assert has_non_positive(mag["Mag"]) is False
    assert has_non_positive(re_im["Re"]) is True


def test_duplicate_current_temp_labeling_and_group_suffix(tmp_path: Path) -> None:
    p1 = tmp_path / "5534_0_MB3_A_33_5S_1.5mA_20oC_-15dBm.csv"
    p2 = tmp_path / "5534_0_MB3_A_33_5S_1.5mA_20oC_-15dBm_1.csv"
    p3 = tmp_path / "5534_0_MB3_A_33_5S_2.0mA_20oC_-15dBm.csv"
    for p in (p1, p2, p3):
        _write_sample_csv(p)

    entries = [MeasurementEntry.from_measurement(load_vna_file(p)) for p in (p1, p2, p3)]
    dup_count = refresh_entries_metadata(entries, include_suffix_in_group=False)

    assert dup_count == 2
    assert entries[0].label == "1.5 mA, 20 °C [-15dBm]"
    assert entries[1].label == "1.5 mA, 20 °C [-15dBm_1]"
    assert entries[2].label == "2.0 mA, 20 °C"

    # Including suffix in group separates the two 1.5 mA measurements into distinct groups.
    dup_count_split = refresh_entries_metadata(entries, include_suffix_in_group=True)
    assert dup_count_split == 0
    assert entries[0].group == "5534_0_MB3_A_33_5S_-15dBm"
    assert entries[1].group == "5534_0_MB3_A_33_5S_-15dBm_1"
    assert entries[0].label == "1.5 mA, 20 °C"


def test_main_window_offscreen_smoke(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from spark.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    p1 = tmp_path / "5534_0_MB3_A_33_5S_1.5mA_20oC_-15dBm.csv"
    p2 = tmp_path / "5534_0_MB3_A_33_5S_2.5mA_20oC_-15dBm.csv"
    _write_sample_csv(p1, s11_re=0.5, s11_im=-0.2)
    _write_sample_csv(p2, s11_re=0.4, s11_im=-0.3)

    window = MainWindow()
    try:
        window._on_file_loaded(load_vna_file(p1))
        window._on_file_loaded(load_vna_file(p2))
        window._on_load_finished()
        assert window._file_table.rowCount() == 2

        # Switch Y scale to Log on Re & Im (contains negative Im values -> symlog fallback).
        log_idx = window._combo_yscale.findData("log")
        window._combo_yscale.setCurrentIndex(log_idx)
        app.processEvents()
        assert window._axes.get_yscale() == "symlog"
        assert "symlog" in window._log_box.toPlainText()

        # Switch back to linear and test Z and Y plotting with custom Z0.
        lin_idx = window._combo_yscale.findData("linear")
        window._combo_yscale.setCurrentIndex(lin_idx)
        z_idx = window._combo_quantity.findData("z")
        window._combo_quantity.setCurrentIndex(z_idx)
        window._spin_z0.setValue(75.0)
        app.processEvents()
        assert "Omega" in window._axes.get_ylabel()
        assert "75" in window._axes.get_title()
        # Re(Z) solid, Im(Z) dashed (axhline at y=0 is line 0, then Re/Im pairs).
        data_lines = [ln for ln in window._axes.get_lines() if ln.get_label() != "_nolegend_" or ln.get_linestyle() == "--"]
        assert any(ln.get_linestyle() == "--" for ln in window._axes.get_lines()[1:])

        y_idx = window._combo_quantity.findData("y")
        window._combo_quantity.setCurrentIndex(y_idx)
        app.processEvents()
        assert "mS" in window._axes.get_ylabel()

        # Verify all views render cleanly on Z and Y without label formatting errors.
        for qty in ("s11", "z", "y"):
            window._combo_quantity.setCurrentIndex(window._combo_quantity.findData(qty))
            for view_key in ("re_im", "mag", "re", "im"):
                window._combo_view.setCurrentIndex(window._combo_view.findData(view_key))
                app.processEvents()
    finally:
        window.close()
