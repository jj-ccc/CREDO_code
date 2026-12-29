"""Test whether the proposed gap looks more like a common return than broad noise."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from credo.learners import activity
from credo.learners.rows import context


def consensus(x, data, weak=2.2, admit=3.0, tol=0.02):
    mask, sig, scale, z = data
    noise = np.maximum(0.005, np.quantile(abs(z[~mask]), 0.96, axis=0))
    strength = np.mean(np.log1p((z / noise) ** 2), axis=1)
    prev = x - sig * z
    returns = (x - prev) / np.maximum(abs(prev), 0.08 * sig)
    # Under a common transient, a channel is quiet or moves by the common factor.
    live = abs(returns) > tol
    p = np.median(np.where(live, returns, 0.0), axis=1)
    err = np.minimum(abs(returns), abs(returns - p[:, None]))
    joint = (np.mean(live, axis=1) >= 0.5) & (np.max(err, axis=1) < tol)
    return ((mask & (strength >= weak)) | (strength > admit)) & ~joint


def predict(x, mask, cycles=8, power=1.0, trust=1.0, peer=0.0, bursts=16.0, shrink=0.05):
    t, keep, s, v, period, strength = activity.state(x, mask)
    rate = activity.exposure(keep, v, period, cycles, shrink)
    pred = activity.bridge(x, mask, t, s, rate, power, 25.0, bursts, trust)
    if peer > 0:
        dv = np.minimum(abs(np.diff(x, prepend=x[:1], axis=0)) / s, 4.0)
        for j in range(x.shape[1]):
            a = activity.exposure(keep, dv[:, j], period, cycles, shrink)
            r = rate * (1.0 - peer) + peer * a * (rate.mean() / max(a.mean(), 1.0e-8))
            pred[:, j] = activity.bridge(
                x[:, j : j + 1], mask, t, s[j : j + 1], r, power, 25.0, bursts, trust
            )[:, 0]
    y = x.copy()
    y[mask] = pred
    return y
