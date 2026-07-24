"""Spectral analysis helpers: windowing, coherent gain, dB spectra."""

from __future__ import annotations

import numpy as np

from dsp.dft import dft, dft_freqs
from dsp.fft import fft, is_power_of_two
from dsp.windows import get_window


def apply_window(
    x: np.ndarray,
    window: str = "hann",
    *,
    beta: float = 8.6,
) -> np.ndarray:
    """Pointwise multiply ``x`` by a named window of the same length."""
    x = np.asarray(x)
    w = get_window(window, x.size, beta=beta)
    return x * w


def coherent_gain(window: np.ndarray) -> float:
    """Mean of the window — scale factor for tone amplitude recovery."""
    w = np.asarray(window, dtype=float)
    return float(np.mean(w))


def spectrum(
    x: np.ndarray,
    fs: float,
    *,
    window: str | None = None,
    beta: float = 8.6,
    normalize: str = "dft",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute complex spectrum and bin frequencies.

    If ``window`` is set, apply it first. ``normalize``:
      - ``'dft'``: raw DFT / FFT sum (tone peak ≈ N/2 for real cos of amp 1)
      - ``'amp'``: divide by N (or by N * coherent gain if windowed) for amplitude
    """
    x = np.asarray(x, dtype=complex)
    n = x.size
    if window is not None:
        w = get_window(window, n, beta=beta)
        x = x * w
        cg = coherent_gain(w)
    else:
        cg = 1.0

    if is_power_of_two(n):
        X = fft(x)
    else:
        X = dft(x)

    if normalize == "amp":
        X = X / (n * cg)
    elif normalize == "dft":
        pass
    else:
        raise ValueError("normalize must be 'dft' or 'amp'")

    freqs = dft_freqs(n, fs)
    return freqs, X


def spectrum_db(
    x: np.ndarray,
    fs: float,
    *,
    window: str | None = "hann",
    beta: float = 8.6,
    eps: float = 1e-12,
    one_sided: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Magnitude spectrum in dB (relative to peak), optional one-sided view."""
    freqs, X = spectrum(x, fs, window=window, beta=beta, normalize="dft")
    mag = np.abs(X)
    if one_sided:
        n = X.size
        half = n // 2 + 1
        freqs = freqs[:half]
        mag = mag[:half]
        # Double non-DC / non-Nyquist bins for real signals (energy view)
        if n > 2:
            mag = mag.copy()
            mag[1:-1] *= 2.0
    mag_db = 20.0 * np.log10(mag / (np.max(mag) + eps) + eps)
    return freqs, mag_db


def bin_for_frequency(f_hz: float, n: int, fs: float) -> float:
    """DFT bin index (may be non-integer) corresponding to ``f_hz``."""
    return f_hz * n / float(fs)


def is_coherent(f_hz: float, n: int, fs: float, *, tol: float = 1e-9) -> bool:
    """True if ``f_hz`` lands exactly on a DFT bin (integer periods in the record)."""
    k = bin_for_frequency(f_hz, n, fs)
    return abs(k - round(k)) < tol
