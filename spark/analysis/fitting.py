"""Least-squares fits of standard curves to a section of a plot (Story 10)."""

from __future__ import annotations

import numpy as np
from numpy.polynomial import polynomial as P

#: Model name -> formula shown to the user. Coefficients are returned in order a, b, c, d.
MODELS = {
    "Linear": "y = a + b·x",
    "Quadratic": "y = a + b·x + c·x²",
    "Cubic": "y = a + b·x + c·x² + d·x³",
    "Logarithmic": "y = a + b·ln(x)",
    "Exponential": "y = a·exp(b·x)",
}
_DEGREE = {"Linear": 1, "Quadratic": 2, "Cubic": 3}

#: Fewest points accepted for any fit.
MIN_POINTS = 5


def evaluate(model: str, coeffs, x: np.ndarray) -> np.ndarray:
    """Value of the fitted curve at ``x``."""
    x = np.asarray(x, dtype=float)
    if model == "Logarithmic":
        return coeffs[0] + coeffs[1] * np.log(x)
    if model == "Exponential":
        return coeffs[0] * np.exp(coeffs[1] * x)
    return P.polyval(x, coeffs)


def fit_curve(x: np.ndarray, y: np.ndarray, model: str) -> tuple[np.ndarray, float]:
    """Fit ``model`` to the points; return (coefficients a, b, ..., R²).

    The logarithmic fit needs x > 0. The exponential fit is done as a straight line
    through ln|y|, so all y values must have the same sign. Raises ValueError otherwise.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown fit model: {model!r}")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if x.size < MIN_POINTS:
        raise ValueError(f"at least {MIN_POINTS} points are needed in the selected range")

    if model == "Logarithmic":
        if np.any(x <= 0):
            raise ValueError("the logarithmic fit needs x > 0")
        coeffs = P.polyfit(np.log(x), y, 1)
    elif model == "Exponential":
        sign = np.sign(y[0])
        if sign == 0 or np.any(np.sign(y) != sign):
            raise ValueError("the exponential fit needs y values that are all > 0 or all < 0")
        ln_a, b = P.polyfit(x, np.log(sign * y), 1)
        coeffs = np.array([sign * np.exp(ln_a), b])
    else:
        coeffs = P.polyfit(x, y, _DEGREE[model])

    residual = np.sum((y - evaluate(model, coeffs, x)) ** 2)
    total = np.sum((y - y.mean()) ** 2)
    r_squared = 1.0 - residual / total if total > 0 else float("nan")
    return coeffs, float(r_squared)
