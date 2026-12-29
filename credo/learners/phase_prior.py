"""Reliability of a phase correction trained exclusively on independent CREDO self-checks."""

import numpy as np
from . import timing, clock
from credo.proposals.repair import spread


def enrich(x, items):
    scale = spread(x)
    step = spread(np.diff(x, axis=0))
    T, C = x.shape
    der, ref, coef = clock.signals(x)
    slow, other, strength = clock.signals(x, 4)
    steady = np.mean(np.diff(x, axis=0) == 0, 0)

    def sim(v, w):
        return np.dot(v, w) / max(0.01, np.sqrt(np.dot(v, v) * np.dot(w, w)))

    proposals = []
    obs = []
    for item in items:
        (
            c,
            a,
            b,
            d,
            k,
            eff,
            rev,
            rho,
            h,
            corr,
            j,
            total,
            off,
            rhythm,
            trend,
            density,
            j2,
            harm,
        ) = item
        if off > 0.21 or h < -0.1 or corr < 0.01 or j < 0.42:
            continue
        if eff < 3.0 or k < 0.915:
            continue
        lag = abs(d)
        t = b if d < 0 else a
        far = a if d < 0 else b
        i = np.arange(max(a, a - d), min(b, b - d))
        if len(i) < 8 or np.mean(np.isfinite(x[i, c]) & np.isfinite(x[i + d, c])) < 0.95:
            continue
        target = x[i + d, c] - x[i, c]
        dist = np.nanmean(abs(target)) / step[c]
        if dist < 0.24:
            continue
        uu = der[i, c]
        new = der[i + d, c]
        p = ref[i, c]
        ss = slow[i, c]
        s1 = slow[i + d, c]
        r = other[i, c]
        v = x[t - lag : t + lag, c]
        dv = np.diff(v)
        if not np.isfinite(v).all():
            continue
        loc = np.diff(x[max(0, t - lag * 3) : min(T, t + lag * 3), c])
        light = np.nanquantile(abs(loc), 0.7)
        turn = np.mean(dv[:-1] * dv[1:] < 0)
        rough = np.std(np.diff(dv)) / max(1.0e-8, np.std(dv))
        impulse = max(abs(dv)) / step[c]
        burst = np.mean(abs(dv) > 0.65 * step[c])
        denom = max(0.05 * step[c], light)
        width = abs(x[far, c] - x[far - 1, c]) / denom
        tau = abs(x[t, c] - x[t - 1, c]) / denom
        # Bound autocorrelation statistics so the classifier cannot distinguish
        # marginal changes of the same high-coherence observation.
        features = [
            min(k, 0.96),
            min(eff, 9),
            min(rev, 3),
            rho,
            h,
            corr,
            min(j, 16),
            min(total, 80),
            max(off, 0.1),
            rhythm,
            trend,
            density,
            min(j2, 6),
            harm,
            step[c] / scale[c],
            steady[c],
            dist,
            strength[c],
            sim(uu, p),
            sim(new, p),
            sim(ss, r),
            sim(s1, r),
            sim(new, p) - sim(uu, p),
            sim(s1, r) - sim(ss, r),
            turn,
            rough,
            min(8.0, impulse),
            burst,
            min(width, 12),
            min(tau, 12),
            light / step[c],
            np.std(v) / step[c],
            sim(dv[:-1], dv[1:]),
            np.nanmean(abs(loc) > 0.15 * step[c]),
            np.nanmean(abs(dv) > 0.15 * step[c]),
        ]
        proposals.append((c, a, b, d))
        obs.append(features)
    return np.asarray(proposals, dtype=np.int32).reshape(-1, 4), np.asarray(
        obs, dtype=np.float32
    ).reshape(-1, 35)


def suggestion(v, a, b, d):
    if d < 0:
        head = np.linspace(v[a - 1], v[a], 2 - d)[1:-1]
        return np.r_[head, v[a : b + d]]
    tail = np.linspace(v[b - 1], v[b], 2 + d)[1:-1]
    return np.r_[v[a + d : b], tail]


def target(x, xf, scale, items):
    """Oracle regression target using only the known artificial perturbation."""
    d = []
    for c, a, b, lag in items:
        delta = (suggestion(xf[:, c], a, b, lag) - xf[a:b, c]) / scale[c]
        correction = (x[a:b, c] - xf[a:b, c]) / scale[c]
        num = np.nansum(correction * delta)
        mass = np.nansum(delta**2)
        d.append((num, mass))
    return np.asarray(d, dtype=float).reshape(-1, 2)
