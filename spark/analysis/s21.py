"""Pure NumPy helpers for the S21 modulation response (backlog Story 8).

No Qt / Matplotlib dependencies, so everything here is easy to unit test and can be
reused by the -3 dB bandwidth methods (Story 9).
"""

from __future__ import annotations

import numpy as np

#: A bandwidth is "the frequency where the response has dropped by 3 dB".
BANDWIDTH_DROP_DB = 3.0

#: Number of lowest-frequency points averaged for the normalisation reference.
#: Default agreed in ``open_questions.md`` (item 1, PO answer still pending).
DEFAULT_REFERENCE_POINTS = 5


def s21_magnitude_db(s21: np.ndarray) -> tuple[np.ndarray, int]:
    """Return ``(20*log10(|S21|), masked_count)``.

    Points where ``|S21|`` is zero or non-finite cannot be expressed in dB; they are
    returned as ``NaN`` and counted in ``masked_count``.
    """
    mag = np.abs(np.asarray(s21, dtype=np.complex128))
    valid = np.isfinite(mag) & (mag > 0.0)
    db = np.full(mag.shape, np.nan, dtype=np.float64)
    db[valid] = 20.0 * np.log10(mag[valid])
    return db, int(np.count_nonzero(~valid))


def validate_reference_points(n_points: float) -> int:
    """Validate the number of reference points (must be a whole number >= 1)."""
    try:
        n = int(n_points)
        is_whole = float(n_points) == n
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Reference point count must be an integer >= 1, got {n_points!r}.") from exc
    if not is_whole or n < 1:
        raise ValueError(f"Reference point count must be an integer >= 1, got {n_points!r}.")
    return n


def low_frequency_reference_db(
    s21_db: np.ndarray,
    freq_hz: np.ndarray,
    n_points: int = DEFAULT_REFERENCE_POINTS,
) -> float:
    """Mean dB value of the ``n_points`` lowest-frequency finite points.

    The points are picked by frequency (not by array position), so the result does
    not depend on the order of the rows in the file. If fewer than ``n_points``
    finite points exist, all of them are used. Returns ``NaN`` when there are none.
    """
    n = validate_reference_points(n_points)
    db = np.asarray(s21_db, dtype=np.float64)
    freq = np.asarray(freq_hz, dtype=np.float64)
    if db.shape != freq.shape:
        raise ValueError(
            f"s21_db and freq_hz must have the same shape, got {db.shape} and {freq.shape}."
        )

    usable = np.flatnonzero(np.isfinite(db) & np.isfinite(freq))
    if usable.size == 0:
        return float("nan")
    lowest = usable[np.argsort(freq[usable], kind="stable")][:n]
    return float(np.mean(db[lowest]))


def normalize_s21_db(
    s21_db: np.ndarray,
    freq_hz: np.ndarray,
    n_points: int = DEFAULT_REFERENCE_POINTS,
) -> tuple[np.ndarray, float]:
    """Subtract the low-frequency reference level; return ``(normalised_db, reference_db)``."""
    reference = low_frequency_reference_db(s21_db, freq_hz, n_points)
    return np.asarray(s21_db, dtype=np.float64) - reference, reference


def minus_3db_level_db(reference_db: float) -> float:
    """Absolute dB level that lies 3 dB below the reference (low-frequency) level."""
    return float(reference_db) - BANDWIDTH_DROP_DB
