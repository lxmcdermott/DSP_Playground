"""Linear / circular convolution and correlation from first principles."""

from __future__ import annotations

import numpy as np

from dsp.dft import dft, idft
from dsp.fft import fft, ifft, is_power_of_two


def linear_convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Direct linear convolution ``y[n] = sum_k x[k] h[n-k]``."""
    x_in = np.asarray(x)
    h_in = np.asarray(h)
    real_out = not (np.iscomplexobj(x_in) or np.iscomplexobj(h_in))
    x = np.asarray(x_in, dtype=complex)
    h = np.asarray(h_in, dtype=complex)
    n_out = x.size + h.size - 1
    y = np.zeros(n_out, dtype=complex)
    for n in range(n_out):
        s = 0j
        for k in range(x.size):
            j = n - k
            if 0 <= j < h.size:
                s += x[k] * h[j]
        y[n] = s
    return np.real(y) if real_out else y


def circular_convolve(x: np.ndarray, h: np.ndarray, n: int | None = None) -> np.ndarray:
    """N-point circular convolution via DFT (pads/truncates to ``n``)."""
    x_in = np.asarray(x)
    h_in = np.asarray(h)
    real_out = not (np.iscomplexobj(x_in) or np.iscomplexobj(h_in))
    x = np.asarray(x_in, dtype=complex)
    h = np.asarray(h_in, dtype=complex)
    if n is None:
        n = max(x.size, h.size)
    xp = _pad_or_trim(x, n)
    hp = _pad_or_trim(h, n)
    if is_power_of_two(n):
        y = ifft(fft(xp) * fft(hp))
    else:
        y = idft(dft(xp) * dft(hp))
    return np.real(y) if real_out else y


def correlate(x: np.ndarray, y: np.ndarray, *, mode: str = "full") -> np.ndarray:
    """Cross-correlation ``r[l] = sum_n x[n] conj(y[n-l])`` via convolution with time-reversed conj(y).

    ``mode`` is ``'full'`` (default) or ``'same'`` (centered, length of ``x``).
    """
    x_in = np.asarray(x)
    y_in = np.asarray(y)
    real_out = not (np.iscomplexobj(x_in) or np.iscomplexobj(y_in))
    x = np.asarray(x_in, dtype=complex)
    y = np.asarray(y_in, dtype=complex)
    # correlation = x * conj(y reversed)
    y_rev = np.conjugate(y[::-1])
    r = linear_convolve(x, y_rev)
    if mode == "full":
        out = r
    elif mode == "same":
        start = (y.size - 1) // 2
        out = r[start : start + x.size]
    else:
        raise ValueError("mode must be 'full' or 'same'")
    return np.real(out) if real_out else out


def _pad_or_trim(a: np.ndarray, n: int) -> np.ndarray:
    if a.size == n:
        return a.copy()
    if a.size < n:
        out = np.zeros(n, dtype=complex)
        out[: a.size] = a
        return out
    return a[:n].copy()
