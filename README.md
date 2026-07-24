# Lyons DSP Playground

Educational Python implementations and Jupyter notebooks for concepts from
Richard Lyons' *Understanding Digital Signal Processing*.

Algorithms are written from first principles in the `dsp` package. Parameters
are set in code cells at the top of each notebook — change a value and re-run.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

## Run notebooks

```powershell
jupyter notebook notebooks
```

Or open any notebook under `notebooks/` in VS Code / Cursor with the `.venv`
kernel selected.

## Notebooks

| Notebook | Topics |
|----------|--------|
| `01_signals_and_sampling.ipynb` | Tones, noise, chirps, aliasing |
| `02_windowing.ipynb` | Common windows, mainlobe / sidelobes |
| `03_dft_from_first_principles.ipynb` | Naive DFT / IDFT |
| `04_fft.ipynb` | Radix-2 FFT vs DFT / NumPy |
| `05_convolution_correlation.ipynb` | Linear/circular conv, correlation |
| `06_fir_filters.ipynb` | Windowed-sinc FIR designs |
| `07_spectral_leakage_analysis.ipynb` | Leakage, scalloping, windows |
| `08_decimation_interpolation.ipynb` | Integer upsample / downsample |

## Package layout

```
dsp/
  signals.py      # tone, noise, chirp, pulse generators
  windows.py      # rect, hann, hamming, blackman, bartlett, kaiser
  dft.py          # DFT / IDFT from the definition
  fft.py          # radix-2 Cooley–Tukey FFT
  convolution.py  # linear/circular convolution, correlation
  fir.py          # window-method FIR design
  spectral.py     # leakage helpers, magnitude spectra
  resample.py     # decimation / interpolation
  plot.py         # shared matplotlib helpers
```
