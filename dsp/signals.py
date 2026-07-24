"""Basic discrete-time test signals."""

from __future__ import annotations

import numpy as np


def time_axis(n: int, fs: float) -> np.ndarray:
    """Sample times ``t[n] = n / fs`` for ``n = 0 .. N-1``."""
    return np.arange(n, dtype=float) / float(fs)


def tone(
    f0: float,
    n: int,
    fs: float,
    *,
    amp: float = 1.0,
    phase: float = 0.0,
    complex_: bool = False,
) -> np.ndarray:
    """Single complex exponential or real cosine at frequency ``f0`` Hz."""
    t = time_axis(n, fs)
    if complex_:
        return amp * np.exp(1j * (2 * np.pi * f0 * t + phase))
    return amp * np.cos(2 * np.pi * f0 * t + phase)


def multi_tone(
    freqs: list[float] | tuple[float, ...],
    n: int,
    fs: float,
    *,
    amps: list[float] | tuple[float, ...] | None = None,
    phases: list[float] | tuple[float, ...] | None = None,
) -> np.ndarray:
    """Sum of real cosines."""
    freqs = list(freqs)
    if amps is None:
        amps = [1.0] * len(freqs)
    if phases is None:
        phases = [0.0] * len(freqs)
    if not (len(amps) == len(phases) == len(freqs)):
        raise ValueError("freqs, amps, and phases must have the same length")
    x = np.zeros(n, dtype=float)
    for f0, a, p in zip(freqs, amps, phases):
        x += tone(f0, n, fs, amp=a, phase=p)
    return x


def noise(n: int, *, amp: float = 1.0, seed: int | None = None) -> np.ndarray:
    """Zero-mean unit-variance Gaussian noise scaled by ``amp``."""
    rng = np.random.default_rng(seed)
    return amp * rng.standard_normal(n)


def pulse(n: int, width: int, *, start: int = 0, amp: float = 1.0) -> np.ndarray:
    """Rectangular pulse of ``width`` samples starting at index ``start``."""
    if width < 0:
        raise ValueError("width must be non-negative")
    x = np.zeros(n, dtype=float)
    end = min(n, start + width)
    begin = max(0, start)
    if begin < end:
        x[begin:end] = amp
    return x


def impulse(n: int, *, at: int = 0, amp: float = 1.0) -> np.ndarray:
    """Unit impulse (Kronecker delta) at sample ``at``."""
    x = np.zeros(n, dtype=float)
    if 0 <= at < n:
        x[at] = amp
    return x


def chirp(
    f_start: float,
    f_end: float,
    n: int,
    fs: float,
    *,
    amp: float = 1.0,
    phase: float = 0.0,
) -> np.ndarray:
    """Linear frequency sweep (chirp) from ``f_start`` to ``f_end`` Hz."""
    t = time_axis(n, fs)
    duration = (n - 1) / float(fs) if n > 1 else 0.0
    if duration == 0.0:
        return np.array([amp * np.cos(phase)])
    k = (f_end - f_start) / duration
    # Instantaneous phase: 2π (f0 t + ½ k t²) + φ
    theta = 2 * np.pi * (f_start * t + 0.5 * k * t**2) + phase
    return amp * np.cos(theta)
