"""Variance-clock bridges for a row-wide drop in observation reliability."""

import numpy as np
from scipy.ndimage import uniform_filter1d


def state(x, mask):
    diff = np.diff(x, prepend=x[:1], axis=0)
    keep = ~(mask | np.roll(mask, 1))
    keep[0] = False
    s = np.maximum(1e-9, np.nanmedian(abs(diff[keep]), axis=0))
    v = np.median(np.minimum(abs(diff) / s, 5.0), axis=1)
    v = np.minimum(v, np.quantile(v[keep], 0.87))
    u = (v - np.mean(v[keep])) * keep
    ac = []
    for k in range(2, 33):
        q = keep[:-k] & keep[k:]
        a = u[k:][q]
        b = u[:-k][q]
        ac.append((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1.0e-10))
    period = np.argmax(ac) + 2
    t = np.arange(len(x))
    return t, keep, s, v, period, ac[period - 2]


def exposure(keep, v, period, cycles, shrink):
    rate = np.zeros_like(v)
    for j in range(period):
        q = slice(j, None, period)
        e = uniform_filter1d(v[q] * keep[q], 2 * cycles + 1)
        mass = uniform_filter1d(keep[q].astype(float), 2 * cycles + 1)
        rate[q] = (e + shrink * np.mean(v[keep])) / (mass + shrink)
    return rate


def bridge(x, mask, t, s, activity, power, cap, bursts, trust):
    left = np.maximum.accumulate(np.where(mask, -1, t))
    right = np.minimum.accumulate(np.where(mask, len(x), t)[::-1])[::-1]
    i = t[mask]
    l = left[mask]
    h = right[mask]
    l = np.where(l < 0, h, l)
    h = np.where(h >= len(x), l, h)
    a = x[l].copy()
    b = x[h].copy()
    for edge, p, d in [(a, l, -1), (b, h, 1)]:
        j = (p + d).clip(0, len(x) - 1)
        k = (p + 2 * d).clip(0, len(x) - 1)
        diff = edge - x[j]
        far = edge - x[k]
        # An isolated anchor on a volatile but otherwise quiet channel is often stale.
        other = b if d < 0 else a
        u = np.minimum(abs(diff), abs(other - edge))
        consistent = (abs(other - x[j]) < 0.35 * u) & (abs(far) > 0.55 * u)
        good = ~(mask[j] | mask[k])
        pull = (u > bursts * s) & consistent & good[:, None]
        if trust:
            edge[pull] += trust * (x[j] - edge)[pull]
    v = activity / np.mean(activity)
    q = np.cumsum(np.clip(v**power, 1.0 / cap, cap))
    f = ((q[i] - q[l]) / np.maximum(q[h] - q[l], 1e-8)).clip(0, 1)
    return a + (b - a) * f[:, None]


def refine(
    ev,
    y,
    mask,
    cycles=8,
    power=2.5,
    shrink=0.05,
    cap=25.0,
    bursts=15.0,
    trust=0.75,
    min_ac=0.055,
    period=None,
    weight=0.9,
):
    if not mask.any():
        return 0
    x = ev.x
    if not hasattr(ev, "volatility"):
        ev.volatility = state(x, mask)
    t, keep, s, v, k, strength = ev.volatility
    if strength < min_ac:
        return 0
    rate = exposure(keep, v, period or k, cycles, shrink)
    pred = bridge(x, mask, t, s, rate, power, cap, bursts, trust)
    y[mask] += weight * (pred - y[mask])
    return int(k), float(strength)
