"""Remove residual low-frequency drift after the v7 adaptive beat manifold pass."""

import numpy as np
from scipy.ndimage import uniform_filter1d


def smooth(z, width):
    return uniform_filter1d(z, size=max(1, int(round(width))), axis=0, mode="reflect")


def predict(x, y, rr, sig, span=24, width=1.0, weight=0.9, quiet=False):
    # The original beat corrections, summed across leads, locate the disturbed intervals.
    # No timestamps, sample-rate constants, noise labels or pre-defined segment layout enter.
    scale = np.asarray(sig)
    activity = smooth(np.mean(((y - x) / scale) ** 2, axis=1), 3 * rr)
    disturbed = activity > 0.055
    local = smooth(y, rr * width)
    typical = smooth(local, span * rr)
    if quiet:
        good = (~disturbed).astype(float)
        anchor = smooth(local * good[:, None], span * rr)
        mass = smooth(good, span * rr)[:, None]
        typical = np.where(mass > 0.18, anchor / np.maximum(mass, 0.01), typical)
    residual = local - typical
    energy = smooth(residual**2, rr * 3)
    ref = energy[~disturbed] if (~disturbed).sum() > rr * 3 else energy
    floor = np.median(ref, axis=0)
    lam = np.clip(1.0 - floor / np.maximum(energy, 1e-14), 0, weight)
    lam[(lam < 0.2) | (~disturbed[:, None])] = 0
    delta = lam * residual
    k = int(2 * rr)
    for c in range(x.shape[1]):
        starts = np.arange(0, len(x), k)
        avg = np.add.reduceat(abs(delta[:, c]), starts) / np.diff(np.r_[starts, len(x)])
        delta[np.repeat(avg < 0.2 * scale[c], k)[: len(x)], c] = 0
    return y - delta
