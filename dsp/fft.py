"""Radix-2 Cooley–Tukey FFT (educational implementation)."""

from __future__ import annotations

import numpy as np


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def bit_reverse_indices(n: int) -> np.ndarray:
    """Permutation indices for bit-reversed ordering of length ``n`` (power of 2)."""
    bits = int(np.log2(n))
    idx = np.arange(n)
    rev = np.zeros(n, dtype=int)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    return rev


def fft(x: np.ndarray) -> np.ndarray:
    """Iterative in-place-style radix-2 FFT. Length must be a power of two."""
    x = np.asarray(x, dtype=complex).copy()
    n = x.size
    if not is_power_of_two(n):
        raise ValueError(f"FFT length must be a power of two, got N={n}")
    # Bit-reverse reorder
    x = x[bit_reverse_indices(n)]
    # Butterfly stages
    m = 2
    while m <= n:
        half = m // 2
        w_m = np.exp(-2j * np.pi / m)
        for k in range(0, n, m):
            w = 1.0 + 0j
            for j in range(half):
                t = w * x[k + j + half]
                u = x[k + j]
                x[k + j] = u + t
                x[k + j + half] = u - t
                w *= w_m
        m *= 2
    return x


def ifft(X: np.ndarray) -> np.ndarray:
    """Inverse FFT via conjugated forward FFT (length must be power of two)."""
    X = np.asarray(X, dtype=complex)
    n = X.size
    # ifft(x) = conj(fft(conj(X))) / N
    return np.conjugate(fft(np.conjugate(X))) / n


def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Recursive radix-2 FFT (clearer but slower). Power-of-two length."""
    x = np.asarray(x, dtype=complex)
    n = x.size
    if n == 1:
        return x.copy()
    if not is_power_of_two(n):
        raise ValueError(f"FFT length must be a power of two, got N={n}")
    even = fft_recursive(x[0::2])
    odd = fft_recursive(x[1::2])
    w = np.exp(-2j * np.pi * np.arange(n // 2) / n)
    return np.concatenate([even + w * odd, even - w * odd])
