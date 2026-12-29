"""Whole-row posterior checks and shape-preserving interpolation."""

import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from credo.learners.rows import context
from credo.learners.spectrum import linear
from credo.learners import activity


def profile(x, y):
    mask = np.any(x != y, axis=1)
    u = context(x, mask)
    sig = np.maximum(1.0e-10, 1.4826 * np.median(abs(x[mask] - u[mask]), axis=0))
    velocity = abs(np.diff(x, axis=0)[~(mask[1:] | mask[:-1])]) / sig
    scale = np.median(velocity, axis=0)
    z = (x - u) / sig
    return mask, sig, scale, z


def motion(scale):
    if np.quantile(scale, 0.8) < 0.004:
        return "idle"
    if np.median(scale) > 0.025:
        return "busy"
    if np.mean(scale < 0.002) < 0.3:
        return "slow"
    return "steps"


def detect(profile, threshold=0.08, require=0.40, add=0.60, top=2.0):
    # In a coherent switch only a subset of the coordinates is usually active.
    mask, sig, scale, z = profile
    size = np.minimum(1.0, abs(z))
    evidence = np.mean(size > threshold, axis=1)
    reject = (evidence < require) & (np.median(size, axis=1) < top * threshold)
    new = (evidence > add) & (np.mean(size, axis=1) > max(0.13, threshold * 1.8))
    return (mask & ~reject) | new


def interpolation(x, mask):
    time = np.arange(len(x))
    loc = np.flatnonzero(mask)
    obs = ~mask
    t = time[obs]
    j = np.clip(loc, t[0], t[-1])
    a = x[obs]
    u = linear(np.where(mask[:, None], np.nan, x))
    p = PchipInterpolator(t, a, axis=0)(j)
    spline = CubicSpline(t, a, axis=0, bc_type="natural")(j)
    left = np.maximum.accumulate(np.where(mask, 0, time))[loc].clip(t[0], t[-1])
    right = np.minimum.accumulate(np.where(mask, len(x) - 1, time)[::-1])[::-1][loc].clip(t[0], t[-1])
    l = x[left]
    h = x[right]
    low = np.minimum(l, h)
    high = np.maximum(l, h)
    mono = spline.clip(low, high)
    bracket = (left > 0) & (right < len(x) - 1)
    return (
        dict(lin=u[loc], pchip=p, cubic=spline, mono=mono, mixture=0.65 * p + 0.35 * mono),
        left,
        right,
    )
