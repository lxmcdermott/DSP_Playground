"""Common window functions (Lyons-style)."""

from __future__ import annotations

import numpy as np

window_names = ("rect", "hann", "hamming", "blackman", "bartlett", "kaiser")


def rectangular(m: int) -> np.ndarray:
    return np.ones(m, dtype=float)


def hann(m: int) -> np.ndarray:
    if m == 1:
        return np.ones(1, dtype=float)
    n = np.arange(m, dtype=float)
    return 0.5 - 0.5 * np.cos(2 * np.pi * n / (m - 1))


def hamming(m: int) -> np.ndarray:
    if m == 1:
        return np.ones(1, dtype=float)
    n = np.arange(m, dtype=float)
    return 0.54 - 0.46 * np.cos(2 * np.pi * n / (m - 1))


def blackman(m: int) -> np.ndarray:
    if m == 1:
        return np.ones(1, dtype=float)
    n = np.arange(m, dtype=float)
    a0, a1, a2 = 0.42, 0.5, 0.08
    return (
        a0
        - a1 * np.cos(2 * np.pi * n / (m - 1))
        + a2 * np.cos(4 * np.pi * n / (m - 1))
    )


def bartlett(m: int) -> np.ndarray:
    if m == 1:
        return np.ones(1, dtype=float)
    n = np.arange(m, dtype=float)
    return 1.0 - np.abs((n - (m - 1) / 2) / ((m - 1) / 2))


def kaiser(m: int, beta: float = 8.6) -> np.ndarray:
    """Kaiser window with shape parameter ``beta`` (I0-normalized)."""
    if m == 1:
        return np.ones(1, dtype=float)
    n = np.arange(m, dtype=float)
    alpha = (m - 1) / 2.0
    t = (n - alpha) / alpha
    return _i0(beta * np.sqrt(np.maximum(0.0, 1.0 - t**2))) / _i0(beta)


def _i0(x: np.ndarray | float) -> np.ndarray:
    """Modified Bessel function I0 via series (enough for window design)."""
    x = np.asarray(x, dtype=float)
    y = np.ones_like(x)
    term = np.ones_like(x)
    # I0(x) = sum ((x/2)^{2k} / (k!)^2)
    for k in range(1, 40):
        term = term * (x / 2.0) ** 2 / (k**2)
        y = y + term
    return y


_WINDOW_FUNCS = {
    "rect": rectangular,
    "rectangular": rectangular,
    "hann": hann,
    "hanning": hann,
    "hamming": hamming,
    "blackman": blackman,
    "bartlett": bartlett,
    "triangle": bartlett,
    "kaiser": kaiser,
}


def get_window(
    name: str,
    m: int,
    *,
    beta: float = 8.6,
) -> np.ndarray:
    """Return a length-``m`` window by name.

    Supported names: rect, hann, hamming, blackman, bartlett, kaiser.
    """
    key = name.lower().strip()
    if key not in _WINDOW_FUNCS:
        raise ValueError(
            f"Unknown window {name!r}. Choose from: {', '.join(window_names)}"
        )
    if m < 1:
        raise ValueError("window length m must be >= 1")
    if key == "kaiser":
        return kaiser(m, beta=beta)
    return _WINDOW_FUNCS[key](m)
