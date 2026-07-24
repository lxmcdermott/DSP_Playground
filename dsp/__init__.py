"""Educational DSP primitives for Lyons Understanding Digital Signal Processing."""

from dsp.signals import chirp, impulse, multi_tone, noise, pulse, tone
from dsp.windows import get_window, window_names
from dsp.dft import dft, idft, dft_freqs, magnitude, phase
from dsp.fft import fft, ifft, is_power_of_two
from dsp.convolution import (
    correlate,
    circular_convolve,
    linear_convolve,
)
from dsp.fir import (
    design_fir_bandpass,
    design_fir_bandstop,
    design_fir_highpass,
    design_fir_lowpass,
    fir_freq_response,
)
from dsp.spectral import apply_window, coherent_gain, spectrum_db
from dsp.resample import decimate, interpolate
from dsp import plot

__all__ = [
    "tone",
    "multi_tone",
    "noise",
    "pulse",
    "chirp",
    "impulse",
    "get_window",
    "window_names",
    "dft",
    "idft",
    "dft_freqs",
    "magnitude",
    "phase",
    "fft",
    "ifft",
    "is_power_of_two",
    "linear_convolve",
    "circular_convolve",
    "correlate",
    "design_fir_lowpass",
    "design_fir_highpass",
    "design_fir_bandpass",
    "design_fir_bandstop",
    "fir_freq_response",
    "apply_window",
    "coherent_gain",
    "spectrum_db",
    "decimate",
    "interpolate",
    "plot",
]
