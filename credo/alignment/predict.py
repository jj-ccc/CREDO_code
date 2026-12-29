"""Fuse forward and backward probability distributions on the original time axis."""

import numpy as np


def decode(d):
    c, start, stop = d["segments"].T
    length = stop - start
    width = np.repeat(length, length)
    channel = np.repeat(c, length)
    offset = np.arange(np.sum(length)) - np.repeat(np.cumsum(length) - length, length)
    t = np.repeat(start, length) + offset
    s = d["scale"][channel]
    m = d["center"][channel]
    return t, channel, offset, width, m, s


def predict(d, original, method="mean", precision=0.0, distance=1.0, lift=0.0, skew=0.0):
    t, c, offset, width, m, s = decode(d)
    data = d["estimates"]
    med = data[:, :, 1]
    val = data[:, :, 3] if method == "mean" else med
    val = val + skew * (data[:, :, 3] - med)
    pred = val * s[:, None] + m[:, None]
    length = np.stack([width - offset, offset + 1], -1)
    q05, q95 = data[:, :, 0], data[:, :, 2]
    uncertainty = np.maximum(0.012, (q95 - q05) / 3.29)
    w = length.astype(float) ** distance / np.power(uncertainty, precision)
    w = np.where(np.isfinite(pred), w, 0.0)
    total = w.sum(1)
    moved = t, c
    base = original[moved]
    y = (np.nan_to_num(pred) * w).sum(1) / np.maximum(1.0e-12, total)
    y = np.where(total > 0, y, base)
    if lift:
        conf = np.min(np.where(w > 0, uncertainty, 100.0), 1)
        y = m + (y - m) * (1 + lift * conf.clip(0, 0.65) ** 2)
    return t, c, y
