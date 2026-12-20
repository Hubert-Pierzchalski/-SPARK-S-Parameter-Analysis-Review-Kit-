"""Tests for the -3 dB bandwidth (Story 9) and curve fitting (Story 10)."""

from __future__ import annotations

import numpy as np
import pytest

from spark.analysis.bandwidth import (
    bandwidth_crossing,
    bandwidth_model_fit,
    crossing_frequency,
    laser_model_db,
    smooth,
)
from spark.analysis.fitting import MODELS, evaluate, fit_curve

FREQ_HZ = np.linspace(20e6, 20e9, 401)


def _laser_s21(fr: float, gamma: float, fp: float, noise_db: float = 0.0) -> np.ndarray:
    """Synthetic S21 following the laser model, with optional noise in dB."""
    db = laser_model_db(FREQ_HZ / 1e9, -12.0, fr, gamma, fp)
    db += np.random.default_rng(1).normal(0.0, noise_db, db.size)
    return 10 ** (db / 20) * np.exp(0.5j)


def _true_bandwidth(fr: float, gamma: float, fp: float) -> float:
    grid = np.linspace(0.0, 20.0, 200001)
    return crossing_frequency(grid, laser_model_db(grid, 0.0, fr, gamma, fp))


def test_smooth_keeps_length_and_constant_values() -> None:
    assert np.allclose(smooth(np.full(10, 3.0)), 3.0)
    assert smooth(np.arange(10.0)).size == 10


def test_crossing_frequency_interpolates_and_reports_nan() -> None:
    freq = np.array([1.0, 2.0, 3.0, 4.0])
    assert crossing_frequency(freq, np.array([0.0, -1.0, -5.0, -9.0])) == pytest.approx(2.5)
    assert np.isnan(crossing_frequency(freq, np.array([0.0, -1.0, -2.0, -2.5])))


@pytest.mark.parametrize("fr, gamma, fp", [(3, 10, 30), (6, 25, 15), (2, 40, 50)])
def test_both_bandwidth_methods_find_the_true_value(fr, gamma, fp) -> None:
    s21 = _laser_s21(fr, gamma, fp, noise_db=0.3)
    truth = _true_bandwidth(fr, gamma, fp)
    f_b, params = bandwidth_model_fit(FREQ_HZ, s21)
    assert bandwidth_crossing(FREQ_HZ, s21) == pytest.approx(truth, rel=0.1)
    assert f_b == pytest.approx(truth, rel=0.02)
    assert params[1] == pytest.approx(fr, rel=0.05)


def test_bandwidth_is_nan_when_response_never_drops_3db() -> None:
    flat = np.full(FREQ_HZ.size, 0.5 + 0j)
    assert np.isnan(bandwidth_crossing(FREQ_HZ, flat))
    assert np.isnan(bandwidth_model_fit(FREQ_HZ, flat)[0])


@pytest.mark.parametrize(
    "model, coeffs",
    [("Linear", [2.0, -0.5]), ("Quadratic", [1.0, 2.0, -0.3]),
     ("Cubic", [1.0, 0.5, -0.2, 0.05]), ("Logarithmic", [3.0, 1.5]),
     ("Exponential", [-2.0, 0.3])],
)
def test_fit_recovers_exact_coefficients(model, coeffs) -> None:
    x = np.linspace(0.5, 5.0, 30)
    fitted, r2 = fit_curve(x, evaluate(model, coeffs, x), model)
    assert np.allclose(fitted, coeffs)
    assert r2 == pytest.approx(1.0)
    assert set(MODELS) == {"Linear", "Quadratic", "Cubic", "Logarithmic", "Exponential"}


def test_fit_rejects_bad_input() -> None:
    x = np.linspace(-1.0, 1.0, 10)
    with pytest.raises(ValueError):
        fit_curve(x, x, "Logarithmic")  # x <= 0
    with pytest.raises(ValueError):
        fit_curve(x, x, "Exponential")  # y changes sign
    with pytest.raises(ValueError):
        fit_curve(x[:3], x[:3], "Linear")  # too few points
