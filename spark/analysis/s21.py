"""S21 modulation response helpers (Story 8)."""

from __future__ import annotations

import numpy as np

#: Number of lowest-frequency points averaged to get the 0 dB reference level.
REFERENCE_POINTS = 5


def s21_db(s21: np.ndarray) -> np.ndarray:
    """Return 20*log10(|S21|); points with |S21| = 0 become NaN."""
    mag = np.abs(np.asarray(s21, dtype=np.complex128))
    with np.errstate(divide="ignore"):
        db = 20.0 * np.log10(mag)
    db[~np.isfinite(db)] = np.nan
    return db


def low_frequency_level_db(
    db: np.ndarray, freq_hz: np.ndarray, n_points: int = REFERENCE_POINTS
) -> float:
    """Mean dB value of the ``n_points`` lowest-frequency points."""
    lowest = np.asarray(db)[np.argsort(freq_hz)][:n_points]
    finite = lowest[np.isfinite(lowest)]
    return float(finite.mean()) if finite.size else float("nan")
