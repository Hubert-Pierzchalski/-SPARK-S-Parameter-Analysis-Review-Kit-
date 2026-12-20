"""Tests for the Smith chart geometry/plot (Story 7) and the S21 response (Story 8)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.figure import Figure

from spark.analysis.s11 import (
    normalized_impedance_to_gamma,
    smith_reactance_circle,
    smith_resistance_circle,
)
from spark.analysis.s21 import (
    BANDWIDTH_DROP_DB,
    DEFAULT_REFERENCE_POINTS,
    low_frequency_reference_db,
    minus_3db_level_db,
    normalize_s21_db,
    s21_magnitude_db,
    validate_reference_points,
)
from spark.gui.models import MeasurementEntry, refresh_entries_metadata
from spark.gui.plotting import (
    plot_complex_plane,
    plot_frequency_quantity,
    plot_s21,
    plot_smith_chart,
)
from spark.io.filenames import parse_filename
from spark.io.vna_loader import Measurement


def _entry(current_ma: float, *, s11_scale: float = 1.0, s21_gain: float = 0.05) -> MeasurementEntry:
    """Synthetic laser-like measurement: resonant S21 and a spiralling S11."""
    freq = np.linspace(20e6, 20e9, 201)
    f_r = (4.0 + 1.2 * current_ma) * 1e9
    s21 = s21_gain * f_r**2 / (f_r**2 - freq**2 + 1j * freq * 2e9)
    z_load = (35.0 - current_ma) + 6j * (freq / 1e9) - 1j * 40.0 / (freq / 1e9 + 0.5)
    s11 = s11_scale * (z_load - 50.0) / (z_load + 50.0)
    name = f"TEST_{current_ma:g}mA_20oC.csv"
    meas = Measurement.from_parsed(
        source_path=Path(name),
        freq_hz=freq,
        s11=s11.astype(np.complex128),
        s21=s21.astype(np.complex128),
        parsed=parse_filename(name),
    )
    return MeasurementEntry.from_measurement(meas)


def _entries(*currents: float, **kwargs) -> list[MeasurementEntry]:
    entries = [_entry(c, **kwargs) for c in currents]
    refresh_entries_metadata(entries, include_suffix_in_group=False)
    return entries


def _new_axes():
    fig = Figure(figsize=(6, 4))
    return fig, fig.add_subplot(111)


# ---------------------------------------------------------------------------
# Smith chart geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("r", [0.0, 0.2, 0.5, 1.0, 2.0, 5.0])
def test_points_with_constant_resistance_lie_on_resistance_circle(r: float) -> None:
    center, radius = smith_resistance_circle(r)
    for x in (-10.0, -2.0, -0.3, 0.0, 0.7, 3.0, 25.0):
        gamma = normalized_impedance_to_gamma(complex(r, x))
        assert abs(gamma - center) == pytest.approx(radius, abs=1e-12)


@pytest.mark.parametrize("x", [-5.0, -1.0, -0.2, 0.2, 0.5, 2.0, 5.0])
def test_points_with_constant_reactance_lie_on_reactance_circle(x: float) -> None:
    center, radius = smith_reactance_circle(x)
    for r in (0.0, 0.1, 0.5, 1.0, 4.0, 50.0):
        gamma = normalized_impedance_to_gamma(complex(r, x))
        assert abs(gamma - center) == pytest.approx(radius, abs=1e-12)


def test_smith_landmarks() -> None:
    assert normalized_impedance_to_gamma(1.0 + 0j) == pytest.approx(0.0)  # matched
    assert normalized_impedance_to_gamma(0.0 + 0j) == pytest.approx(-1.0)  # short
    assert abs(normalized_impedance_to_gamma(0.0 + 2j)) == pytest.approx(1.0)  # pure reactance


def test_smith_circle_input_validation() -> None:
    with pytest.raises(ValueError):
        smith_resistance_circle(-0.1)
    with pytest.raises(ValueError):
        smith_reactance_circle(0.0)


def test_smith_gamma_matches_impedance_formula() -> None:
    """Gamma from Smith helper must invert Z = Z0 (1 + S11) / (1 - S11) from Story 5."""
    from spark.analysis.impedance import calculate_impedance

    s11 = np.array([0.3 - 0.4j, -0.5 + 0.1j, 0.0 + 0j])
    z_ohm, _ = calculate_impedance(s11, z0_ohm=50.0)
    back = np.array([normalized_impedance_to_gamma(z / 50.0) for z in z_ohm])
    assert back == pytest.approx(s11)


# ---------------------------------------------------------------------------
# S21 helpers
# ---------------------------------------------------------------------------


def test_s21_magnitude_db_values_and_masking() -> None:
    db, masked = s21_magnitude_db(np.array([1.0, 0.1j, 0.0, np.nan], dtype=np.complex128))
    assert db[0] == pytest.approx(0.0)
    assert db[1] == pytest.approx(-20.0)
    assert np.isnan(db[2]) and np.isnan(db[3])
    assert masked == 2


def test_low_frequency_reference_uses_lowest_frequencies_not_array_order() -> None:
    freq = np.array([5.0, 1.0, 3.0, 2.0, 4.0])  # unsorted on purpose
    db = np.array([-50.0, -10.0, -30.0, -20.0, -40.0])
    # three lowest frequencies are 1, 2, 3 -> dB -10, -20, -30
    assert low_frequency_reference_db(db, freq, 3) == pytest.approx(-20.0)


def test_low_frequency_reference_edge_cases() -> None:
    freq = np.array([1.0, 2.0, 3.0])
    db = np.array([-1.0, np.nan, -3.0])
    # NaN is ignored; asking for more points than available uses what exists
    assert low_frequency_reference_db(db, freq, 10) == pytest.approx(-2.0)
    assert np.isnan(low_frequency_reference_db(np.full(3, np.nan), freq, 5))
    with pytest.raises(ValueError):
        low_frequency_reference_db(db, freq[:2], 5)


@pytest.mark.parametrize("bad", [0, -1, 2.5, "x", None])
def test_validate_reference_points_rejects_bad_values(bad) -> None:
    with pytest.raises(ValueError):
        validate_reference_points(bad)


def test_validate_reference_points_accepts_whole_numbers() -> None:
    assert validate_reference_points(5) == 5
    assert validate_reference_points(5.0) == 5
    assert validate_reference_points("7") == 7


def test_normalize_and_minus_3db_level() -> None:
    freq = np.linspace(1.0, 10.0, 10)
    db = np.linspace(-20.0, -29.0, 10)
    normalised, ref = normalize_s21_db(db, freq, n_points=2)
    assert ref == pytest.approx(-20.5)
    assert normalised[:2].mean() == pytest.approx(0.0)
    assert minus_3db_level_db(ref) == pytest.approx(ref - BANDWIDTH_DROP_DB)
    assert BANDWIDTH_DROP_DB == 3.0 and DEFAULT_REFERENCE_POINTS == 5


# ---------------------------------------------------------------------------
# Plot functions (Agg backend, no GUI)
# ---------------------------------------------------------------------------


def test_plot_smith_chart_draws_grid_and_one_trace_per_entry() -> None:
    fig, ax = _new_axes()
    warnings = plot_smith_chart(ax, _entries(2, 4, 6))
    fig.canvas.draw()

    assert warnings == []
    labelled = [l for l in ax.get_lines() if not l.get_label().startswith("_")]
    assert len(labelled) == 3  # legend entries (also used by the external legend)
    assert ax.get_aspect() == 1.0
    # 5 resistance circles + 10 reactance arcs + the outer circle
    assert len(ax.patches) == 16
    assert "Smith chart" in ax.get_title()


def test_plot_smith_chart_reports_points_outside_unit_circle() -> None:
    fig, ax = _new_axes()
    warnings = plot_smith_chart(ax, _entries(3, s11_scale=1.5))
    assert any("outside the unit circle" in w for w in warnings)
    assert ax.get_xlim()[1] > 1.15  # view widens so nothing is cut off


def test_plot_smith_chart_empty_selection() -> None:
    fig, ax = _new_axes()
    assert plot_smith_chart(ax, []) == []
    assert ax.get_title() == "No measurements selected"


def test_plot_s21_raw_marks_minus_3db_below_each_low_frequency_level() -> None:
    entries = _entries(2, 6, s21_gain=0.05)
    fig, ax = _new_axes()
    warnings = plot_s21(ax, entries)

    assert warnings == []
    traces = [l for l in ax.get_lines() if not l.get_label().startswith("_")]
    assert len(traces) == 2
    assert ax.get_ylabel() == r"$|S_{21}|$ [dB]"

    expected_level = 20 * np.log10(0.05) - 3.0  # low-frequency |S21| is ~ gain
    level_lines = [l for l in ax.get_lines() if l.get_linestyle() == ":"]
    assert len(level_lines) == 2
    for line in level_lines:
        assert line.get_ydata()[0] == pytest.approx(expected_level, abs=0.05)


def test_plot_s21_normalised_starts_near_zero_and_has_single_minus_3db_line() -> None:
    fig, ax = _new_axes()
    plot_s21(ax, _entries(2, 6, 10), normalize=True, n_ref_points=3)

    traces = [l for l in ax.get_lines() if not l.get_label().startswith("_")]
    assert len(traces) == 3
    for line in traces:
        assert np.mean(line.get_ydata()[:3]) == pytest.approx(0.0, abs=1e-9)

    dashed = [l for l in ax.get_lines() if l.get_linestyle() == "--"]
    assert len(dashed) == 1
    assert dashed[0].get_ydata()[0] == pytest.approx(-3.0)
    assert "normalised" in ax.get_ylabel()


def test_plot_s21_handles_bad_input_without_raising() -> None:
    entries = _entries(3)
    entries[0].measurement.s21[5] = 0.0  # |S21| = 0 cannot be shown in dB
    fig, ax = _new_axes()
    warnings = plot_s21(ax, entries, n_ref_points=0, x_scale="log", y_scale="log")

    assert any("Invalid number of reference points" in w for w in warnings)
    assert any("masked 1" in w for w in warnings)
    assert any("already logarithmic" in w for w in warnings)
    assert ax.get_xscale() == "log"
    assert ax.get_yscale() == "linear"


def test_plot_s21_empty_selection() -> None:
    fig, ax = _new_axes()
    assert plot_s21(ax, []) == []
    assert ax.get_title() == "No measurements selected"


def test_switching_views_on_one_axes_leaves_no_leftover_state() -> None:
    """The GUI reuses a single Axes; a Smith chart must not leak into later plots."""
    entries = _entries(2, 6)
    fig, ax = _new_axes()

    plot_smith_chart(ax, entries)
    plot_s21(ax, entries)
    fig.canvas.draw()
    assert ax.get_aspect() == "auto"
    assert all(spine.get_visible() for spine in ax.spines.values())
    assert ax.get_xlim()[0] == pytest.approx(-0.98, abs=0.05)  # 0.02..20 GHz + margin
    assert ax.get_xlim()[1] == pytest.approx(21.0, abs=0.1)

    plot_smith_chart(ax, entries)
    plot_frequency_quantity(ax, entries, quantity="z", view="re_im")
    fig.canvas.draw()
    assert ax.get_aspect() == "auto"
    assert all(spine.get_visible() for spine in ax.spines.values())

    plot_complex_plane(ax, entries, quantity="y")
    fig.canvas.draw()
    assert all(spine.get_visible() for spine in ax.spines.values())
