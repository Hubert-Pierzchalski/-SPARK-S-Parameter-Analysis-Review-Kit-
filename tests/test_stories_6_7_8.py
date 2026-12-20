"""Tests for the complex plane (Story 6), Smith chart (Story 7) and S21 plot (Story 8)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np
import pytest

from spark.analysis.s21 import low_frequency_level_db, s21_db
from spark.gui.models import MeasurementEntry
from spark.gui.plotting import plot_complex_plane, plot_s21, plot_smith_chart
from spark.io.filenames import parse_filename
from spark.io.vna_loader import Measurement


def _entry(current_ma: int) -> MeasurementEntry:
    name = f"laser_{current_ma}mA_25oC.csv"
    freq = np.linspace(20e6, 10e9, 50)
    s = 0.5 * np.exp(-1j * freq / 2e9)
    m = Measurement.from_parsed(
        source_path=Path(name), freq_hz=freq, s11=s, s21=s, parsed=parse_filename(name)
    )
    return MeasurementEntry.from_measurement(m)


def _labels(ax) -> list[str]:
    return [line.get_label() for line in ax.get_lines() if not line.get_label().startswith("_")]


def test_s21_db_and_zero_magnitude() -> None:
    db = s21_db(np.array([1.0, 0.1, 0.0]))
    assert db[0] == pytest.approx(0.0)
    assert db[1] == pytest.approx(-20.0)
    assert np.isnan(db[2])


def test_low_frequency_level_uses_lowest_frequencies() -> None:
    freq = np.array([5.0, 1.0, 2.0, 4.0, 3.0, 6.0])
    db = np.array([-50.0, -1.0, -2.0, -4.0, -3.0, -60.0])
    assert low_frequency_level_db(db, freq, n_points=3) == pytest.approx(-2.0)


@pytest.mark.parametrize("quantity", ["s11", "z", "y"])
def test_complex_plane_overlays_measurements(quantity: str) -> None:
    ax = Figure().add_subplot()
    plot_complex_plane(ax, [_entry(30), _entry(10)], quantity=quantity)
    assert _labels(ax) == ["10 mA, 25 °C", "30 mA, 25 °C"]
    assert "Re}" in ax.get_xlabel() and "Im}" in ax.get_ylabel()


def test_smith_chart_draws_grid_and_s11() -> None:
    ax = Figure().add_subplot()
    entry = _entry(10)
    plot_smith_chart(ax, [entry])
    assert len(ax.patches) == 1 + 5 + 10  # unit circle + resistance + reactance circles
    s11_line = [line for line in ax.get_lines() if line.get_label() == entry.label][0]
    assert np.allclose(s11_line.get_xdata(), entry.measurement.s11.real)


def test_s21_normalised_starts_at_zero_and_marks_minus_3db() -> None:
    ax = Figure().add_subplot()
    plot_s21(ax, [_entry(10)], normalize=True)
    curve = [line for line in ax.get_lines() if line.get_label() == "10 mA, 25 °C"][0]
    assert curve.get_ydata()[0] == pytest.approx(0.0, abs=0.1)
    assert any(np.allclose(line.get_ydata(), -3.0) for line in ax.get_lines())


def test_empty_selection_does_not_fail() -> None:
    ax = Figure().add_subplot()
    for plot in (plot_complex_plane, plot_smith_chart, plot_s21):
        plot(ax, [])
        assert ax.get_title() == "No measurements selected"
