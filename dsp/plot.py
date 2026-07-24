"""Shared Matplotlib helpers for notebooks."""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from dsp.dft import dft_freqs, magnitude, phase
from dsp.spectral import spectrum_db


def plot_time(
    x: np.ndarray,
    fs: float | None = None,
    *,
    ax=None,
    title: str = "Time domain",
    label: str | None = None,
    marker: bool = False,
) -> plt.Axes:
    """Plot a real (or real-part) sequence vs time or sample index."""
    x = np.asarray(x)
    y = np.real(x) if np.iscomplexobj(x) else x
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))
    if fs is None:
        n = np.arange(y.size)
        ax.plot(n, y, label=label, marker="o" if marker else None, markersize=3)
        ax.set_xlabel("Sample index n")
    else:
        t = np.arange(y.size) / float(fs)
        ax.plot(t, y, label=label, marker="o" if marker else None, markersize=3)
        ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if label:
        ax.legend()
    return ax


def plot_spectrum(
    x: np.ndarray,
    fs: float,
    *,
    ax=None,
    title: str = "Magnitude spectrum",
    window: str | None = "hann",
    beta: float = 8.6,
    db: bool = True,
    one_sided: bool = True,
    label: str | None = None,
) -> plt.Axes:
    """Plot magnitude spectrum (dB or linear) of ``x``."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))
    if db:
        freqs, mag = spectrum_db(
            x, fs, window=window, beta=beta, one_sided=one_sided
        )
        ax.plot(freqs, mag, label=label)
        ax.set_ylabel("Magnitude (dB rel. peak)")
    else:
        from dsp.spectral import spectrum

        freqs, X = spectrum(x, fs, window=window, beta=beta, normalize="dft")
        mag = magnitude(X)
        if one_sided:
            half = X.size // 2 + 1
            freqs, mag = freqs[:half], mag[:half]
        ax.plot(freqs, mag, label=label)
        ax.set_ylabel("|X[k]|")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if label:
        ax.legend()
    return ax


def plot_time_and_spectrum(
    x: np.ndarray,
    fs: float,
    *,
    window: str | None = "hann",
    title: str = "",
) -> tuple[plt.Figure, Sequence[plt.Axes]]:
    """Two-panel time + spectrum figure."""
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), constrained_layout=True)
    plot_time(x, fs, ax=axes[0], title=title or "Time domain")
    plot_spectrum(x, fs, ax=axes[1], window=window, title="Spectrum")
    return fig, axes


def plot_freq_response(
    freqs: np.ndarray,
    H: np.ndarray,
    *,
    ax=None,
    title: str = "Frequency response",
    one_sided: bool = True,
    db: bool = True,
    label: str | None = None,
) -> plt.Axes:
    """Plot FIR/IIR frequency response magnitude from ``(freqs, H)``."""
    freqs = np.asarray(freqs)
    H = np.asarray(H)
    if one_sided:
        # Assume freqs span 0 .. fs (full DFT); take up to Nyquist
        n = freqs.size
        half = n // 2 + 1
        freqs = freqs[:half]
        H = H[:half]
    mag = np.abs(H)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))
    if db:
        ax.plot(freqs, 20 * np.log10(mag + 1e-12), label=label)
        ax.set_ylabel("Magnitude (dB)")
    else:
        ax.plot(freqs, mag, label=label)
        ax.set_ylabel("|H(f)|")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if label:
        ax.legend()
    return ax


def plot_phase_response(
    freqs: np.ndarray,
    H: np.ndarray,
    *,
    ax=None,
    title: str = "Phase response",
    one_sided: bool = True,
    unwrap: bool = True,
) -> plt.Axes:
    freqs = np.asarray(freqs)
    H = np.asarray(H)
    if one_sided:
        half = freqs.size // 2 + 1
        freqs = freqs[:half]
        H = H[:half]
    phi = phase(H, unwrap=unwrap)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))
    ax.plot(freqs, phi)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Phase (rad)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return ax


def stem_complex_bins(
    X: np.ndarray,
    fs: float,
    *,
    max_bins: int | None = None,
) -> tuple[plt.Figure, Sequence[plt.Axes]]:
    """Stem plots of Re/Im or Mag/Phase for DFT bins (educational)."""
    X = np.asarray(X)
    freqs = dft_freqs(X.size, fs)
    if max_bins is not None:
        freqs = freqs[:max_bins]
        X = X[:max_bins]
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), constrained_layout=True)
    axes[0].stem(freqs, np.real(X), basefmt=" ")
    axes[0].set_title("Real part")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].grid(True, alpha=0.3)
    axes[1].stem(freqs, np.imag(X), basefmt=" ")
    axes[1].set_title("Imag part")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].grid(True, alpha=0.3)
    return fig, axes
