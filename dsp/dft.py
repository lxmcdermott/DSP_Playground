"""Discrete Fourier Transform from the definition (Lyons Ch. 3–4 style)."""

from __future__ import annotations

import numpy as np


def dft(x: np.ndarray) -> np.ndarray:
    """Naive DFT: ``X[k] = sum_{n=0}^{N-1} x[n] exp(-j 2π k n / N)``."""
    x = np.asarray(x, dtype=complex)
    n_len = x.size
    n = np.arange(n_len)
    k = n.reshape(-1, 1)
    twiddles = np.exp(-2j * np.pi * k * n / n_len)
    return twiddles @ x


def idft(X: np.ndarray) -> np.ndarray:
    """Naive IDFT: ``x[n] = (1/N) sum_{k=0}^{N-1} X[k] exp(+j 2π k n / N)``."""
    X = np.asarray(X, dtype=complex)
    n_len = X.size
    k = np.arange(n_len)
    n = k.reshape(-1, 1)
    twiddles = np.exp(+2j * np.pi * n * k / n_len)
    return (twiddles @ X) / n_len


def dft_freqs(n: int, fs: float) -> np.ndarray:
    """Bin center frequencies in Hz for an ``n``-point DFT at sample rate ``fs``."""
    return np.arange(n, dtype=float) * float(fs) / float(n)


def magnitude(X: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(X))


def phase(X: np.ndarray, *, unwrap: bool = False) -> np.ndarray:
    """Phase in radians; optionally unwrap."""
    phi = np.angle(np.asarray(X))
    return np.unwrap(phi) if unwrap else phi


def twiddle_matrix(n: int) -> np.ndarray:
    """Full DFT twiddle matrix W[k, n] = exp(-j 2π k n / N)."""
    n_idx = np.arange(n)
    k = n_idx.reshape(-1, 1)
    return np.exp(-2j * np.pi * k * n_idx / n)
