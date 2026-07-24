"""Window-method FIR filter design (Lyons-style)."""

from __future__ import annotations

import numpy as np

from dsp.windows import get_window


def _ideal_lowpass(num_taps: int, cutoff_hz: float, fs: float) -> np.ndarray:
    """Ideal brick-wall lowpass impulse response (sinc), length ``num_taps``."""
    if num_taps < 1:
        raise ValueError("num_taps must be >= 1")
    fc = cutoff_hz / float(fs)  # normalized cycles/sample
    if not (0.0 < fc < 0.5):
        raise ValueError("cutoff_hz must be between 0 and fs/2")
    m = (num_taps - 1) / 2.0
    n = np.arange(num_taps, dtype=float)
    # Avoid div-by-zero at the center tap: h[m] = 2 fc
    h = np.empty(num_taps, dtype=float)
    center = np.isclose(n, m)
    h[center] = 2.0 * fc
    d = n[~center] - m
    h[~center] = np.sin(2 * np.pi * fc * d) / (np.pi * d)
    return h


def _apply_window(h: np.ndarray, window: str, beta: float) -> np.ndarray:
    w = get_window(window, h.size, beta=beta)
    return h * w


def design_fir_lowpass(
    num_taps: int,
    cutoff_hz: float,
    fs: float,
    *,
    window: str = "hamming",
    beta: float = 8.6,
) -> np.ndarray:
    """Windowed-sinc lowpass FIR."""
    h = _ideal_lowpass(num_taps, cutoff_hz, fs)
    return _apply_window(h, window, beta)


def design_fir_highpass(
    num_taps: int,
    cutoff_hz: float,
    fs: float,
    *,
    window: str = "hamming",
    beta: float = 8.6,
) -> np.ndarray:
    """Spectral inversion of a windowed lowpass (odd length preferred)."""
    if num_taps % 2 == 0:
        raise ValueError("highpass via spectral inversion needs odd num_taps")
    h_lp = design_fir_lowpass(num_taps, cutoff_hz, fs, window=window, beta=beta)
    h = -h_lp
    h[num_taps // 2] += 1.0
    return h


def design_fir_bandpass(
    num_taps: int,
    f_low_hz: float,
    f_high_hz: float,
    fs: float,
    *,
    window: str = "hamming",
    beta: float = 8.6,
) -> np.ndarray:
    """Bandpass = lowpass(f_high) − lowpass(f_low)."""
    if f_low_hz >= f_high_hz:
        raise ValueError("f_low_hz must be < f_high_hz")
    h_high = _ideal_lowpass(num_taps, f_high_hz, fs)
    h_low = _ideal_lowpass(num_taps, f_low_hz, fs)
    return _apply_window(h_high - h_low, window, beta)


def design_fir_bandstop(
    num_taps: int,
    f_low_hz: float,
    f_high_hz: float,
    fs: float,
    *,
    window: str = "hamming",
    beta: float = 8.6,
) -> np.ndarray:
    """Bandstop via spectral inversion of a bandpass (odd length)."""
    if num_taps % 2 == 0:
        raise ValueError("bandstop via spectral inversion needs odd num_taps")
    h_bp = design_fir_bandpass(
        num_taps, f_low_hz, f_high_hz, fs, window=window, beta=beta
    )
    h = -h_bp
    h[num_taps // 2] += 1.0
    return h


def fir_freq_response(
    h: np.ndarray,
    *,
    n_fft: int = 1024,
    fs: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Frequency response via zero-padded FFT.

    Returns ``(freqs_hz, H)`` for ``k = 0 .. n_fft-1`` (full circle).
    Use the first ``n_fft//2 + 1`` bins for a one-sided real-signal view.
    """
    h = np.asarray(h, dtype=complex)
    n_fft = int(n_fft)
    if n_fft < h.size:
        raise ValueError("n_fft must be >= len(h)")
    H = np.fft.fft(h, n=n_fft)
    freqs = np.arange(n_fft, dtype=float) * float(fs) / n_fft
    return freqs, H
