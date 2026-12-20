"""Pure array helpers for complex S-parameter/quantity views and axis-scale checks."""

from __future__ import annotations

import numpy as np


def hz_to_ghz(freq_hz: np.ndarray) -> np.ndarray:
    """Convert frequencies from Hz to GHz."""
    return np.asarray(freq_hz, dtype=np.float64) * 1e-9


def complex_view_arrays(values: np.ndarray, view: str) -> dict[str, np.ndarray]:
    """Extract array series for the requested view ('re_im', 'mag', 're', 'im')."""
    arr = np.asarray(values, dtype=np.complex128)
    if view == "re_im":
        return {"Re": np.real(arr), "Im": np.imag(arr)}
    if view == "mag":
        return {"Mag": np.abs(arr)}
    if view == "re":
        return {"Re": np.real(arr)}
    if view == "im":
        return {"Im": np.imag(arr)}
    raise ValueError(f"Unsupported view: {view!r}")


def s11_view_arrays(s11: np.ndarray, view: str) -> dict[str, np.ndarray]:
    """Extract S11 series for the requested view ('re_im', 'mag', 're', 'im')."""
    return complex_view_arrays(s11, view)


def has_non_positive(values: np.ndarray) -> bool:
    """Return True if any finite value in the array is <= 0."""
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return bool(finite.size > 0 and np.any(finite <= 0.0))
