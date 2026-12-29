"""Intermittent loads. Learn an inward two-sided smoother for recurrent bursts."""

import numpy as np
from pathlib import Path
import json, sys, time


from credo.proposals.repair import spread


def channels(x):
    z = (x - np.nanmedian(x, axis=0)) / spread(x)
    q = np.nanpercentile(z, [0.3, 8, 95, 99.9], axis=0)
    floor = np.mean(abs(z - q[0]) < 0.06, axis=0)
    return np.flatnonzero((floor > 0.055) & (q[2] > 1.9) & (~np.isfinite(x)).any(0))


def periods(z):
    # Infer the strongest common recurrence in the signed, clipped velocity.
    d = np.diff(z, axis=0)
    d = np.nan_to_num(np.tanh(d))
    d -= d.mean(0)
    rho = []
    for k in range(3, 49):
        num = (d[:-k] * d[k:]).sum(0)
        den = np.sqrt((d[:-k] ** 2).sum(0) * (d[k:] ** 2).sum(0))
        rho.append(np.mean(num / np.maximum(1.0e-8, den)))
    return int(np.argmax(rho) + 3), float(np.max(rho))
