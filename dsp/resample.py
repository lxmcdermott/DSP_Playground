"""Integer-factor decimation and interpolation with FIR anti-alias / image filters."""

from __future__ import annotations

import numpy as np

from dsp.convolution import linear_convolve
from dsp.fir import design_fir_lowpass


def interpolate(
    x: np.ndarray,
    l: int,
    fs: float,
    *,
    num_taps: int = 63,
    window: str = "hamming",
    beta: float = 8.6,
    filter: bool = True,
) -> tuple[np.ndarray, float]:
    """Upsample by integer ``L``: zero-insert, then optional image-rejection LPF.

    Cutoff is set near ``fs/(2L)`` at the new rate ``L*fs`` (i.e. original Nyquist
    relative to the upsampled grid). Gain ``L`` restores tone amplitude after
    zero-insertion.

    Returns ``(y, fs_new)``.
    """
    if l < 1:
        raise ValueError("L must be >= 1")
    x = np.asarray(x, dtype=float)
    if l == 1:
        return x.copy(), float(fs)

    # Zero-insert
    up = np.zeros(x.size * l, dtype=float)
    up[::l] = x
    fs_new = float(fs) * l

    if not filter:
        return up, fs_new

    # Image rejection: lowpass at original Nyquist in the new sample rate
    cutoff = fs / 2.0 * 0.9  # slightly below original Nyquist
    # At fs_new, that cutoff is still fs/2 Hz
    h = design_fir_lowpass(num_taps, cutoff, fs_new, window=window, beta=beta)
    h = h * l  # compensate for 1/L amplitude loss from zero-insert
    y = np.real(linear_convolve(up, h))
    # Trim group delay to keep length closer to L*len(x)
    delay = (num_taps - 1) // 2
    y = y[delay : delay + up.size]
    return y, fs_new


def decimate(
    x: np.ndarray,
    m: int,
    fs: float,
    *,
    num_taps: int = 63,
    window: str = "hamming",
    beta: float = 8.6,
    filter: bool = True,
) -> tuple[np.ndarray, float]:
    """Downsample by integer ``M``: optional anti-alias LPF, then keep every Mth sample.

    Returns ``(y, fs_new)``.
    """
    if m < 1:
        raise ValueError("M must be >= 1")
    x = np.asarray(x, dtype=float)
    if m == 1:
        return x.copy(), float(fs)

    fs_new = float(fs) / m
    if filter:
        cutoff = (fs / (2.0 * m)) * 0.9
        h = design_fir_lowpass(num_taps, cutoff, fs, window=window, beta=beta)
        filtered = np.real(linear_convolve(x, h))
        delay = (num_taps - 1) // 2
        filtered = filtered[delay : delay + x.size]
    else:
        filtered = x

    y = filtered[::m].copy()
    return y, fs_new
