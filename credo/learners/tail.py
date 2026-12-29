"""Model skewed load measurements with a lower operating limit and a long upper tail."""

import numpy as np
from scipy.ndimage import uniform_filter1d, maximum_filter1d
from . import plateau
from credo.proposals.repair import med, runs


def bound(ev):
    if hasattr(ev, "bounded"):
        return ev.bounded
    x = ev.x
    q = np.nanpercentile(x, [5, 9, 12, 25, 50, 86, 95], axis=0)
    # A persistent lower state has positive temporal mass. No grid is estimated.
    floor = q[1]
    near = abs(x - floor) < 0.035 * ev.s
    state = (
        (near.mean(0) > 0.09)
        & (q[4] - floor < 1.3 * ev.s)
        & (q[6] - q[4] > 1.9 * ev.s)
        & (q[0] > floor - 0.14 * ev.s)
    )
    ev.bounded = state, floor, near
    return ev.bounded


def operate(
    ev,
    y,
    f,
    p,
    margin=0.22,
    alpha=0.75,
    radius=23,
    area=0.07,
    strength=0.0,
    ratio=0.35,
    indirect=False,
    apply=True,
    reset=False,
    flat=0.0,
):
    x = ev.x
    state, floor, near = bound(ev)
    count = 0
    details = []
    if not state.any():
        return 0
    for c in np.flatnonzero(state):
        s = ev.s[c]
        v = (x[:, c] - floor[c]) / s
        observed = np.isfinite(v)
        low = v < -margin
        old = (y[:, c] - floor[c]) / s
        block = (0.5 * (p["block"][:, c] + p["long"][:, c]) - floor[c]) / s
        point = (p["point"][:, c] - floor[c]) / s
        base = (ev.gb[:, c] - floor[c]) / s
        if apply and low.any():
            freq = uniform_filter1d(low.astype(float), radius)
            projection = ratio * point + (1 - ratio) * (0.78 * block + 0.22 * base)
            t = np.maximum(projection, 0.0)
            active = low & (old < 0.0)
            target = old.copy()
            target[active] = np.maximum(0.0, (1 - alpha) * old[active] + alpha * t[active])
            if indirect:
                dst = (freq >= area) & observed
                sel = dst & ((v < -0.02) | (~near[:, c] & (abs(v - t) > 0.3)))
                w = np.clip(strength * freq / area, 0.0, 1.0)
                target[sel] = (1 - w[sel]) * target[sel] + w[sel] * t[sel]
                active |= sel
            if reset:
                # Estimate a locally constant displacement only if the lower
                # quantile is shifted and the masked VAE agrees on its sign.
                support = low & (block - v > 0.20)
                shift = uniform_filter1d(np.where(support, -v, 0.0), radius) / np.maximum(
                    0.05, uniform_filter1d(support.astype(float), radius)
                )
                valid = (freq > area) & observed & ~near[:, c] & (block > v + 0.25 * shift)
                active |= valid
                target[valid] = (1 - strength) * target[valid] + strength * (v[valid] + shift[valid])
            ids = active & (abs(target - v) >= 0.20)
            y[ids, c] = floor[c] + s * target[ids]
            f[ids, c] = True
            count += int(ids.sum())
        if flat:
            freeze, spans, p0, mean, coverage = ev.plateaux[10]
            if not np.any(p0 < 0.18) or np.mean(freeze[:, p0 < 0.18]) < 0.004:
                continue
            for a, b in spans[c]:
                if b - a < 20 or b - a > 480:
                    continue
                if np.mean(abs(old[a:b] - v[a:b])) > 0.2:
                    continue
                pred = (p["flat"][a:b, c] - floor[c]) / s
                target = 0.8 * pred + 0.2 * base[a:b]
                if np.mean(abs(target - v[a:b])) < 0.2 / flat:
                    continue
                y[a:b, c] = x[a:b, c] + s * flat * (target - v[a:b])
                f[a:b, c] = True
                count += int(b - a)
        details.append(int(c))
    return count, details


def impulse(
    ev,
    y,
    f,
    p,
    threshold=3.0,
    amp=1.2,
    similar=0.5,
    range_max=12.0,
    weight=0.8,
    cut=0.2,
    minview=0.45,
    boost=1.0,
):
    x = ev.x
    if not hasattr(ev, "shock"):
        left = np.roll(x, 1, 0)
        right = np.roll(x, -1, 0)
        turn = 0.5 * (left + right)
        step = abs(np.diff(x, axis=0))
        sigma = np.maximum(0.12 * ev.s, np.nanquantile(step, 0.72, axis=0))
        att = np.nan_to_num((x - turn) / ev.s)
        power = abs(att)
        edge = abs(left - right) / ev.s
        one = (x - ev.gl) / ev.s
        two = (x - p["point"]) / ev.s
        vote = np.minimum(one * np.sign(att), two * np.sign(att))
        old = (x - ev.gb) / ev.s
        ratio = old * np.sign(att)
        ev.shock = power, edge, att, vote, ratio, sigma / ev.s
    power, edge, att, vote, ratio, sigma = ev.shock
    cond = (power > np.maximum(amp, threshold * sigma)) & (edge < similar * power) & (power < range_max)
    cond &= (vote > minview * power) & (ratio > cut * power)
    cond[[0, -1]] = False
    cond &= np.isfinite(x) & (x == y)
    if not cond.any():
        return 0
    c = np.where(cond)[1]
    delta = att[cond] * ev.s[c]
    v = x[cond]
    z = 0.5 * (p["point"][cond] + ev.gl[cond])
    candidate = weight * (boost * (v - delta) + (1 - boost) * z) + (1 - weight) * v
    y[cond] = candidate
    f[cond] = True
    return int(len(c))
