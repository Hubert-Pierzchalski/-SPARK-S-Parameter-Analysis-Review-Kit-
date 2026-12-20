"""-3 dB modulation bandwidth of S21 with two independent methods (Story 9).

Method A: direct -3 dB crossing of the smoothed, normalised |S21| curve.
Method B: fit of the two-pole laser response with a parasitic pole, then the -3 dB
          crossing of the fitted model (default from open_questions.md, item 2):

    H(f) = C * fr^2 / (fr^2 - f^2 + j*f*gamma/(2*pi)) * 1 / (1 + j*f/fp)

Frequencies are in GHz and gamma in 1/ns.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from spark.analysis.s21 import REFERENCE_POINTS, low_frequency_level_db, s21_db

#: Width of the moving average used by Method A (odd number of points).
SMOOTH_POINTS = 5


def smooth(values: np.ndarray, n_points: int = SMOOTH_POINTS) -> np.ndarray:
    """Centred moving average over ``n_points``; the ends are padded with the end values."""
    padded = np.pad(np.asarray(values, dtype=float), n_points // 2, mode="edge")
    return np.convolve(padded, np.ones(n_points) / n_points, mode="valid")


def crossing_frequency(freq: np.ndarray, db: np.ndarray, level: float = -3.0) -> float:
    """Frequency where the curve finally drops below ``level`` (linear interpolation).

    ``freq`` must be ascending. Returns NaN if the curve never drops below ``level``.
    """
    above = np.flatnonzero(db >= level)
    if above.size == 0 or above[-1] == len(db) - 1:
        return float("nan")
    i = above[-1]
    return float(freq[i] + (level - db[i]) * (freq[i + 1] - freq[i]) / (db[i + 1] - db[i]))


def _sorted_ghz_db(freq_hz: np.ndarray, s21: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frequency in GHz (ascending, > 0) and |S21| in dB, without non-finite points."""
    order = np.argsort(freq_hz)
    f_ghz = np.asarray(freq_hz, dtype=float)[order] / 1e9
    db = s21_db(np.asarray(s21)[order])
    keep = np.isfinite(db) & (f_ghz > 0)
    return f_ghz[keep], db[keep]


def bandwidth_crossing(freq_hz: np.ndarray, s21: np.ndarray) -> float:
    """Method A: -3 dB bandwidth in GHz from the smoothed, normalised data."""
    f, db = _sorted_ghz_db(freq_hz, s21)
    db = smooth(db)
    return crossing_frequency(f, db - low_frequency_level_db(db, f, REFERENCE_POINTS))


def laser_model_db(f, c_db, fr, gamma, fp):
    """|H(f)| in dB of the laser model (f, fr, fp in GHz; gamma in 1/ns; c_db = level at f = 0)."""
    h = fr**2 / (fr**2 - f**2 + 1j * f * gamma / (2 * np.pi)) / (1 + 1j * f / fp)
    return c_db + 20 * np.log10(np.abs(h))


def bandwidth_model_fit(freq_hz: np.ndarray, s21: np.ndarray) -> tuple[float, tuple | None]:
    """Method B: fit the laser model; return (-3 dB bandwidth in GHz, (c_db, fr, gamma, fp)).

    Returns (NaN, None) if the fit does not converge. The bandwidth is NaN when the fitted
    model does not drop below -3 dB inside the measured frequency range.
    """
    f, db = _sorted_ghz_db(freq_hz, s21)
    if f.size < 5:
        return float("nan"), None
    level = low_frequency_level_db(db, f, REFERENCE_POINTS)
    norm = db - level

    # Starting values: resonance at the peak (or below the -3 dB point if there is no peak),
    # damping from the peak height (|H(fr)| = 2*pi*fr/gamma), parasitic pole well above the data.
    peak = int(np.argmax(norm))
    f3_guess = crossing_frequency(f, norm)
    if norm[peak] > 1.0:
        fr0 = f[peak]
    elif np.isfinite(f3_guess):
        fr0 = f3_guess / 1.55
    else:
        fr0 = f[len(f) // 2]
    gamma0 = max(2 * np.pi * fr0 / 10 ** (max(norm[peak], 0.0) / 20), 1e-2)
    p0 = [level, fr0, gamma0, 2 * f[-1]]
    bounds = ([-np.inf, 1e-3, 1e-3, 1e-3], [np.inf, 10 * f[-1], np.inf, 1e3 * f[-1]])

    try:
        params, _ = curve_fit(laser_model_db, f, db, p0=p0, bounds=bounds, maxfev=20000)
    except (RuntimeError, ValueError, TypeError):
        return float("nan"), None

    grid = np.linspace(0.0, f[-1], 20001)
    model_norm = laser_model_db(grid, *params) - params[0]
    return crossing_frequency(grid, model_norm), tuple(float(p) for p in params)
