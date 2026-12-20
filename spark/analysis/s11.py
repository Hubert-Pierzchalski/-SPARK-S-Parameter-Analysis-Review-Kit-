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


# ---------------------------------------------------------------------------
# Smith chart geometry (Story 7). Everything is expressed in the reflection
# coefficient plane Gamma = (z - 1) / (z + 1), with z = Z / Z0 the normalised impedance.
# ---------------------------------------------------------------------------


def normalized_impedance_to_gamma(z_norm: complex) -> complex:
    """Map a normalised impedance ``z = Z / Z0`` to the reflection coefficient Gamma."""
    z = complex(z_norm)
    return (z - 1.0) / (z + 1.0)


def smith_resistance_circle(r: float) -> tuple[complex, float]:
    """Return ``(center, radius)`` of the constant-resistance circle ``Re(z) = r`` (r >= 0)."""
    if not np.isfinite(r) or r < 0.0:
        raise ValueError(f"Normalised resistance must be finite and >= 0, got {r!r}.")
    return complex(r / (1.0 + r), 0.0), 1.0 / (1.0 + r)


def smith_reactance_circle(x: float) -> tuple[complex, float]:
    """Return ``(center, radius)`` of the constant-reactance circle ``Im(z) = x`` (x != 0).

    Only the part of this circle inside the unit circle belongs to the Smith chart.
    """
    if not np.isfinite(x) or x == 0.0:
        raise ValueError(f"Normalised reactance must be finite and non-zero, got {x!r}.")
    return complex(1.0, 1.0 / x), 1.0 / abs(x)
