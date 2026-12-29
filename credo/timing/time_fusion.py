"""Pooling estimates of time correspondence across lag hypotheses."""

import numpy as np
from . import local_clock as lc


def evidence(x, k, a, b, orientation):
    n = len(x)
    idx = np.arange(n)
    t = idx[:, None] + k[None, :]
    y = x[t.clip(0, n - 1)]
    valid = (t >= 0) & (t < n) & np.isfinite(y) & np.isfinite(x[:, None])
    order = np.clip(1.0 + 0.92 * orientation * np.sign(k), 0.06, 1.94).astype("f")
    p = np.where(valid, (a / (1.002 - a)) * order, 0.0)
    q = np.where(valid, (b / (1.002 - b)) * order, 0.0)
    paired = np.sqrt(p * q)
    mean = (p + q) * 0.5
    raw = np.nan_to_num(y - x[:, None])
    return raw, paired, mean


def candidate(raw, k, odds, mode):
    row = np.arange(len(raw))
    mode0 = odds.argmax(1)
    peak = odds[row, mode0]
    lag = k[mode0]
    if mode == "peak":
        return raw[row, mode0], lag, peak
    if mode == "marginal":
        mass = np.sum(odds, axis=1)
        change = (odds * raw).sum(1) / np.maximum(0.001, mass)
        return change, lag, mass
    if mode == "tempered":
        weight = odds**1.6
        mass = np.sum(weight, axis=1)
        change = (weight * raw).sum(1) / np.maximum(0.00001, mass)
        return change, lag, mass**0.625
    raise KeyError(mode)


def revise(raw, k, paired, mean, step, options):
    source = paired if options["pool"] == "paired" else mean
    u, lag, odds = candidate(raw, k, source, options["mode"])
    return lc.adjust(u, step, odds, lag, bias=options["bias"], start=options["start"])
