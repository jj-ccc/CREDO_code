"""Identify intervals where several natural pauses turn into parallel sloping segments.

Operate in continuous derivative units. The signal can be irregular, no amplitude grid is estimated.
"""

import numpy as np
from credo.proposals.repair import spread, runs


def tracks(x, s, accuracy=0.004, level=0.015, minimum=4, radius=18, change=0.06):
    n, d = x.shape
    v = np.diff(x, axis=0) / s
    sd = spread(v)
    for c in range(d):
        w = v[:, c]
        scale = max(0.025, sd[c])
        background = np.mean(abs(w) < 0.018 * scale)
        if background < 0.07:
            continue
        # Sustained motion of a pause is estimated from the near-zero curvature set.
        ok = (abs(np.diff(w)) < accuracy * scale) & (abs(w[:-1]) > level * scale)
        t = np.flatnonzero(ok)
        if not len(t):
            continue
        slopes = 0.5 * (w[t] + w[t + 1])
        lo = 0
        while lo < len(t):
            u = t[lo]
            hi = lo + 1
            target = slopes[lo]
            while hi < len(t) and t[hi] - t[hi - 1] <= radius:
                diff = slopes[hi] - target
                if abs(diff) > max(2.0 * accuracy * scale, 0.035 * abs(target)):
                    break
                hi += 1
                target += diff / (hi - lo)
            if hi - lo >= 2:
                a = t[lo]
                b = t[hi - 1] + 3
                # Include short isolated holds that support the same rate.
                match = lambda z: abs(z - target) < max(2 * accuracy * scale, 0.04 * abs(target))
                for j in range(max(0, a - radius // 2), a):
                    if match(w[j]):
                        a = j
                        break
                for j in range(min(n - 2, b + radius // 2), b - 1, -1):
                    if match(w[j]):
                        b = j + 2
                        break
                raw = w[a : b - 1]
                support = match(raw)
                if (
                    np.sum(support) >= minimum
                    and np.all(np.isfinite(raw))
                    and np.sum(abs(raw - target) > change * scale) >= 2
                ):
                    confidence = support.mean()
                    repeated = np.sum(np.diff(support.astype(int)) > 0) + int(support[0])
                    yield c, a, b, target, scale, background, confidence, repeated, int(support.sum())
            lo = hi


def estimates(x, base, s, c, a, b, bank):
    # End values and surrounding medians anchor a local state-space estimate.
    n = len(x)
    u = base[:, c]
    t = np.arange(a, b)
    prev = u[max(0, a - 28) : a]
    later = u[b : min(n, b + 28)]
    if not len(prev) or not len(later):
        return {}
    l = prev[-1]
    r = later[0]
    f = (t - a + 1) / (b - a + 1)
    med = np.median(prev) * (1 - f) + np.median(later) * f
    interp = l * (1 - f) + r * f
    return dict(
        median=med,
        bridge=interp,
        block=bank["block"][a:b, c],
        long=bank["long"][a:b, c],
        joint=bank["joint"][a:b, c],
        local=0.6 * interp + 0.4 * med,
        fuse=0.4 * interp + 0.25 * med + 0.2 * bank["block"][a:b, c] + 0.15 * bank["joint"][a:b, c],
    )


def parallel(
    x,
    s,
    cut=0.28,
    trials=5,
    stationary=0.04,
    fraction=0.48,
    amplitude=0.035,
    radius=24,
    pause=0.09,
    width=12,
    level=0.008,
    accuracy=0.0015,
    **kwargs,
):
    for c, a, b, d, v, f, h, k, m in tracks(
        x, s, accuracy=accuracy, level=level, minimum=trials, radius=radius
    ):
        # Simultaneous disappearance of the usual steady state and appearance
        # of a persistent new slope is stronger than either change in isolation.
        if b - a < width or k < 2 or f < pause or h < max(0.11, f * fraction):
            continue
        rate = abs(d) / v
        if rate > cut or abs(d) * (b - a) < amplitude:
            continue
        slope = np.diff(x[a:b, c]) / s[c]
        neutral = abs(slope) < min(abs(d) * 0.45, 0.015 * v)
        if neutral.mean() > stationary:
            continue
        yield c, a, b, d, v, f, h, k, m


def intervals(x, s, extent=9, **opt):
    v = np.diff(x, axis=0) / s
    for c, a, b, d, scale, prob, h, k, m in parallel(x, s, **opt):
        left = max(0, a - extent)
        right = min(len(x) - 1, b + extent - 1)
        w = v[left:right, c]
        stop = (abs(w) < min(0.015 * scale, abs(d) * 0.42)) | ~np.isfinite(w)
        i = np.flatnonzero(stop[: a - left])
        j = np.flatnonzero(stop[b - 1 - left :])
        first = left + i[-1] + 1 if len(i) else a
        last = b + j[0] if len(j) else b
        # Restrict the extrapolation to a small neighborhood of direct support.
        yield int(c), int(first), int(last), float(d), float(scale), float(prob), float(h), int(k), int(
            m
        )


def signals(x, y, s, proposals, prob=None, **opt):
    z = (x - np.nanmedian(x, axis=0)) / s
    records = []
    for c, a, b, d, scale, p, h, count, n in intervals(x, s, **opt):
        if a <= 1 or b >= len(x) - 1:
            continue
        vec = z[a:b, c]
        drop = vec[-1] - z[b, c]
        jump = vec[0] - z[a - 1, c]
        slope = d * (b - a)
        endpoint = max(0.0, np.sign(slope) * drop / (abs(slope) + scale))
        abrupt = max(0.0, np.sign(slope) * jump / (abs(slope) + scale))
        rr = np.mean(abs(y[a:b, c] - x[a:b, c]) > 0.15 * s[c])
        if prob is not None:
            votes = prob[a:b, c]
            drift = float(np.mean(votes[:, 3]))
            splice = float(np.mean(votes[:, 6]))
        else:
            drift = splice = 0.0
        records.append(
            (
                c,
                a,
                b,
                d / scale,
                p,
                h,
                count,
                n,
                slope,
                endpoint,
                abrupt,
                rr,
                drift,
                splice,
            )
        )
    return np.array(records, dtype="f8").reshape(-1, 14)


def waveforms(x, y, s, bank, c, a, b):
    indices = np.arange(a, b)
    f = (indices - a + 1) / (b - a + 1)
    views = {}
    series = y[:, c]
    for width in (8, 24, 64):
        l = series[max(0, a - width) : a]
        r = series[b : b + width]
        views[f"median{width}"] = np.median(l) * (1 - f) + np.median(r) * f
        views[f"mean{width}"] = np.mean(l) * (1 - f) + np.mean(r) * f
    views["block"] = bank["block"][a:b, c]
    views["joint"] = bank["joint"][a:b, c]
    views["bridge"] = series[a - 1] * (1 - f) + series[b] * f
    views["pool"] = np.mean(
        [views[k] for k in ("mean8", "mean24", "median24", "median64", "block", "joint")],
        axis=0,
    )
    views["robust"] = 0.5 * views["median24"] + 0.25 * views["median8"] + 0.25 * views["mean24"]
    views["mix"] = 0.60 * views["robust"] + 0.4 * views["pool"]
    return views
