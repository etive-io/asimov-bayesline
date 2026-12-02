"""Check bayesline's PSD for the end-to-end test is a physical one.

Usage: python check_psd.py <run directory>
"""

import sys

import numpy as np

run_directory = sys.argv[1]
data = np.loadtxt(f"{run_directory}/H1/BWpsd.dat")
assert data.ndim == 2 and data.shape[1] == 2, data.shape
assert data.shape[0] > 1000, f"Suspiciously few PSD rows: {data.shape[0]}"
assert np.all(np.isfinite(data)), "non-finite PSD values"
freq, psd = data[:, 0], data[:, 1]
# Below the 20 Hz minimum frequency bayesline writes a constant placeholder;
# above it the PSD must be a real, positive one.
band = (freq >= 20) & (freq <= 1000)
assert np.all(psd[band] > 0), "non-positive PSD in band"
# Real LIGO strain: the PSD in the sensitive band is of order 1e-47 to 1e-45
# /Hz. Anything outside 1e-50..1e-40 is a units or normalisation failure, not
# a noise-level difference.
in_band = np.median(psd[(freq >= 100) & (freq <= 300)])
assert 1e-50 < in_band < 1e-40, f"PSD at 100-300 Hz is {in_band:.3e}, not strain-like"
print(f"PSD is physical: {data.shape[0]} rows, median 100-300 Hz = {in_band:.3e}")
