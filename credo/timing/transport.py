"""Detect local displacement of the velocity mass associated with natural pauses."""

from credo.proposals.repair import spread
from credo.alignment.slopes import waveforms
from numba import njit
import numpy as np


@njit
def ridges(z, support, epsilon, hop):
    n = len(z)
    ranges = []
    visited = np.zeros(n, dtype=np.bool_)
    for a in range(n):
        u = z[a]
        if visited[a] or not np.isfinite(u) or abs(u) < 0.0015 or abs(u) > 3.0:
            continue
        if support[a] > 0.055:
            continue
        tol = min(0.19 * abs(u), epsilon + 0.004 * abs(u))
        j = a + 1
        count = 1
        stop = a
        events = 1
        neutral = 0
        while j <= stop + hop and j < n:
            if not np.isfinite(z[j]):
                break
            if abs(z[j] - u) < tol:
                if j > stop + 1:
                    events += 1
                stop = j
                count += 1
                u += (z[j] - u) / count
            elif abs(z[j]) < min(0.004, 0.28 * abs(u)):
                break
            j += 1
        if count < 3 or events < 2 or stop - a < 4:
            continue
        gap = stop - a + 1
        # Estimate how surprising the recurrence is under the channel's velocity density.
        background = max(0.0002, support[a])
        rarity = count * np.log(count / (gap * background)) - (count - gap * background)
        if rarity < 4.0 or count < 0.05 * gap:
            continue
        for j in range(a, stop + 1):
            if abs(z[j] - u) < tol:
                visited[j] = True
        ranges.append(
            (
                float(a),
                float(stop + 2),
                u,
                float(count),
                float(events),
                rarity,
                background,
            )
        )
    return ranges


def segments(x, s, eps=0.001, hop=28, radius=24):
    v = np.diff(x, axis=0) / s
    unit = np.maximum(0.025, spread(v))
    tracks = []
    for c in range(x.shape[1]):
        z = np.ascontiguousarray(v[:, c] / unit[c])
        pause = np.mean(abs(z) < 0.008)
        if pause < 0.015:
            continue
        ordered = np.sort(z[np.isfinite(z)])
        tol = np.minimum(0.19 * abs(z), eps + 0.004 * abs(z))
        support = (np.searchsorted(ordered, z + tol) - np.searchsorted(ordered, z - tol)) / max(
            1, len(ordered)
        )
        for a, b, u, k, g, likelihood, prior in ridges(z, support, eps, hop):
            a, b = int(a), int(b)
            l = max(0, a - radius)
            h = min(len(z), b - 1 + radius)
            w = z[l:h]
            neutral = ~np.isfinite(w) | (abs(w) < min(0.008, 0.30 * abs(u)))
            left = np.flatnonzero(neutral[: a - l])
            right = np.flatnonzero(neutral[b - 1 - l :])
            start = l + left[-1] + 1 if len(left) else a
            stop = b + right[0] if len(right) else b
            quality = k / (b - a)
            if not (1 <= start and stop < len(x) - 1):
                continue
            enriched = quality / max(0.03, pause)
            travel = abs(u) * unit[c] * (b - a)
            tracks.append(
                (
                    c,
                    a,
                    b,
                    start,
                    stop,
                    u,
                    k,
                    g,
                    likelihood,
                    prior,
                    quality,
                    pause,
                    enriched,
                    travel,
                )
            )
    return np.array(tracks, dtype="f8").reshape(-1, 14)


def choose(
    tracks,
    count=4,
    pauses=0.025,
    score=9.0,
    ratio=0.22,
    move=0.025,
    groups=2.0,
    length=9,
    extent=15,
    maxprior=0.035,
):
    c, a, b, l, h, u, k, g, e, p, f, prior, r, d = tracks.T
    ok = (
        (k >= count)
        & (prior >= pauses)
        & (e >= score)
        & (r >= ratio)
        & (d >= move)
        & (g >= groups)
        & (b - a >= length)
        & (p < maxprior)
    )
    order = np.argsort(e[ok])
    for row in tracks[ok][order]:
        col, a, b, l, h = map(int, row[:5])
        yield col, max(l, a - extent), min(h, b + extent), row[8]


def restore(x, s, base, bank, tracks, rule, method="mix", weight=0.9):
    result = base.copy()
    for c, a, b, _ in choose(tracks, **rule):
        pred = waveforms(x, base, s, bank, c, a, b)[method]
        if not np.all(np.isfinite(pred)):
            continue
        if np.mean(abs(pred - x[a:b, c])) * weight < 0.2 * s[c]:
            continue
        result[a:b, c] = base[a:b, c] + weight * (pred - base[a:b, c])
    return result
