"""Context-specific guidance on fast signals, after the ordinary review."""

from scipy.ndimage import uniform_filter1d
import numpy as np
from . import jitter


def apply(ev, y, flags, mode, masked, first, second):
    obs = np.isfinite(ev.x)
    a = first["prob"][:, :, 6].astype("float32")
    b = second["prob"][:, :, 6].astype("float32")
    mass = float(np.mean(obs & (a > 0.68) & (abs(first["delta"]) > 0.25)))
    report = dict(strong=mass, n=0)
    if mass < (0.031 if mode == "q1" else 0.022) or (mode == "q1" and jitter.widespread(ev)):
        return report
    eligible = obs & (y == ev.x)
    if mode == "q1":
        p = uniform_filter1d(0.5 * (a + b), 15, axis=0)
        delta = first["delta"]
        sel = eligible & (p > 0.25)
    else:
        delta = 0.5 * (first["delta"] + second["delta"])
        gb = (ev.gb - ev.x) / ev.s
        aux = (0.65 * masked["block"] + 0.35 * masked["long"] - ev.x) / ev.s
        sel = eligible & (a > 0.25) & (gb * delta > 0.0) & (gb * aux > 0.0) & (abs(gb) > 0.25)
    step = 0.8 * delta
    sel &= abs(step) >= 0.2
    y[sel] = ev.x[sel] + (step * ev.s)[sel]
    flags[sel] = True
    report["n"] = int(sel.sum())
    return report
