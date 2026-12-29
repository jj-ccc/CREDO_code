"""Estimate where coherent motion stops supporting a proposed lag.

Infer a local alignment probability before and after each query. The predictor is not
given the offset from the proposed boundary; the self-check has a limited set of durations.
"""

import numpy as np
from . import lag
from credo.proposals.repair import spread
from scipy.ndimage import uniform_filter1d


def oriented(x, c, step, refs, rev):
    v = []
    for i, (obs, p, rho) in enumerate(refs):
        a = obs[:, c].clip(-3.0, 3.0)
        b = p[:, c].clip(-3.0, 3.0)
        if rev:
            a, b = a[::-1], b[::-1]
            if i != 2:
                a, b = np.roll(a, 1), np.roll(b, 1)
        v.append((a, b, float(rho[c])))
    raw = x[::-1, c] if rev else x[:, c]
    u = np.arcsinh(np.nan_to_num(np.diff(raw, prepend=raw[:1]) / step[c])).clip(-4, 4)
    return raw, u, v


def build(x, s, ids, q, threshold=0.1, stride=8, reach=505, random=False, seed=456):
    n = len(x)
    refs = lag.references(x, s)
    step = spread(np.diff(x, axis=0))
    rng = np.random.default_rng(seed)
    for c in range(x.shape[1]):
        for rev in (False, True):
            idx = np.flatnonzero((ids[:, 0] == c) & (q >= threshold) & ((ids[:, 2] > 0) == rev))
            if not len(idx):
                continue
            u, v, views = oriented(x, c, step, refs, rev)
            if random:
                # Draw uniformly on both sides of the most common training boundary,
                # retaining continuous support over offsets.
                r = 1 + rng.integers(0, reach, (len(idx), max(1, reach // stride)))
            else:
                r = np.broadcast_to(
                    1 + np.arange(0, reach, stride),
                    (len(idx), len(range(0, reach, stride))),
                )
            b = ids[idx, 1]
            if rev:
                b = n - b
            k = abs(ids[idx, 2])
            t = b[:, None] - r
            prev = t - k[:, None]
            ii, jj = np.where((prev > 0) & (t < n))
            if not len(ii):
                continue
            ii, t, prev, dist = ii, t[ii, jj], prev[ii, jj], r[ii, jj]
            source = idx[ii]
            delta = (u[prev] - u[t]) / step[c]
            impulse = abs(v)
            width = uniform_filter1d(v * v, 65).clip(0.025, 6.0) ** 0.5
            noise = impulse / width

            def fixed(a):
                return np.full(len(t), a)

            features = [
                q[source],
                fixed(step[c] / s[c]),
                fixed(np.mean(impulse < 0.01)),
                np.arcsinh(abs(delta)),
                impulse[prev],
                impulse[t],
                width[t],
                width[prev],
                noise[t],
                noise[prev],
            ]
            spans = np.asarray([8, 28, 76, 160])

            def windows(i):
                a = (i[:, None] - spans).clip(0, n)
                e = (i[:, None] + spans).clip(0, n)
                return (
                    a,
                    e,
                    np.maximum(1, i[:, None] - a),
                    np.maximum(1, e - i[:, None]),
                )

            lo, hi, den1, den2 = windows(t)

            def both(v):
                prefix = np.cumsum(np.r_[0.0, v], dtype=float)
                return (prefix[t, None] - prefix[lo]) / den1, (prefix[hi] - prefix[t, None]) / den2

            def add(v):
                before, after = both(v)
                features.extend([*before.T, *after.T])

            add(noise.clip(0, 8.0))
            add(impulse)
            # Compare predictive coherence across multiple offsets, using sums on the raw
            # time axis. The putative shift can keep only one side of the reference intact.
            for vi, (obs, p, rho) in enumerate(views):
                features.append(fixed(rho))
                old = obs * p
                features.extend([(obs[prev] - obs[t]) * p[t], obs[prev] * p[prev]])
                a, b1 = both(old)
                a1, b2 = both(obs * obs)
                a2, b3 = both(p * p)
                z1 = a / np.sqrt(0.005 + a1 * a2)
                z2 = b1 / np.sqrt(0.005 + b2 * b3)
                shifted = np.zeros((len(t), 8))
                for offset in np.unique(k):
                    mask = k[ii] == offset
                    dot = np.roll(obs, int(offset)) * p
                    integral = np.cumsum(np.r_[0.0, dot], dtype=float)
                    before = (integral[t[mask], None] - integral[lo[mask]]) / den1[mask]
                    after = (integral[hi[mask]] - integral[t[mask], None]) / den2[mask]
                    shifted[mask, :4] = before / np.sqrt(0.005 + a1[mask] * a2[mask]) - z1[mask]
                    shifted[mask, 4:] = after / np.sqrt(0.005 + b2[mask] * b3[mask]) - z2[mask]
                features.extend([*shifted.T, *z1[:, 1:3].T, *z2[:, 1:3].T])
            a = n - 1 - t if rev else t
            p = n - 1 - prev if rev else prev
            yield c, source, a, p, dist, np.nan_to_num(np.column_stack(features)).astype("f")


def grids(x, s, ids, q, model, **kw):
    values = []
    for c, src, a, p, d, f in build(x, s, ids, q, **kw):
        y = model.predict(f, thread_count=1).clip(0.0, 1.0)
        values.append(np.column_stack([src, d, y]))
    return np.concatenate(values) if values else np.empty((0, 3))


def point_scores(x, s, ids, q, models, **kw):
    rows = []
    for c, src, t, p, d, features in build(x, s, ids, q, **kw):
        score = np.zeros(len(d))
        hold = ids[src, 1] // 2048 % 2
        for k, net in enumerate(models):
            active = hold == k
            if active.any():
                score[active] = net.predict(features[active], thread_count=1)
        rows.append(np.column_stack([src, d, score.clip(0.0, 1.0)]))
    return np.concatenate(rows) if rows else np.empty((0, 3))


def prepare(x, s, ids, q, values):
    # Put all corrections on the observed time axis. Compare competing delays by local
    # reliability at each time point.
    unit = np.minimum(s, 1.6 * spread(np.diff(x, axis=0)))
    rows = []
    if not len(values):
        return rows
    n = len(x)
    for batch in np.split(values, np.flatnonzero(np.diff(values[:, 0])) + 1):
        idx = int(batch[0, 0])
        c, b, d = ids[idx]
        off = np.arange(1, int(batch[-1, 1]) + 1)
        t = b - off if d < 0 else b + off - 1
        valid = (t >= 0) & (t < n) & (t + d >= 0) & (t + d < n)
        t, off = t[valid], off[valid]
        delta = x[t + d, c] - x[t, c]
        m = np.isfinite(delta)
        t, off, delta = t[m], off[m], delta[m]
        if not len(t):
            continue
        posterior = np.interp(off, batch[:, 1], batch[:, 2])
        rows.append((c, t, d, off, delta, q[idx], posterior, unit[c]))
    return rows


def apply(
    x,
    rows,
    opening=0.30,
    cut=0.28,
    power=1.0,
    tail=0.30,
    weight=1.0,
    sustain=0.0,
    support=0.0,
    limit=0.2,
):
    best = np.zeros_like(x, dtype="f")
    candidates = []
    for c, t, d, j, delta, q, posterior, unit in rows:
        if q < opening:
            continue
        prob = posterior
        if sustain:
            from scipy.ndimage import uniform_filter1d

            a = uniform_filter1d(prob, min(61, len(t)))
            prob = (1.0 - sustain) * prob + sustain * a
        if tail:
            factor = np.clip((j - 230) / 260, 0.0, 1.0)
            prob = prob * (1.0 - tail * factor)
        if support:
            prob = (1.0 - support) * prob + support * q * np.clip(1.0 - (j - 115) / 310.0, 0.0, 1.0)
        amp = weight * np.maximum(0.0, prob) ** power
        good = (prob >= cut) & (abs(delta) > 0.01 * unit)
        if not good.any() or np.mean(np.abs(amp[good] * delta[good])) < limit * unit:
            continue
        g = t[good]
        score = prob[good] * (0.72 + 0.28 * q)
        idx = score > best[g, c]
        if not idx.any():
            continue
        loc = g[idx]
        best[loc, c] = score[idx]
        candidates.append((c, loc, (amp[good] * delta[good])[idx]))
    out = x.copy()
    for c, t, z in candidates:
        out[t, c] = x[t, c] + z
    return out, best


def consensus(ids, q):
    # The direction of a timing error is exchangeable a priori. Estimate the
    # directional imbalance using only the most decisive sites.
    large = q > 0.8
    k = np.abs(ids[large, 2])
    if len(k) < 6 or len(np.unique(ids[large, 0])) < 2:
        return 0.0
    w = (q[large] - 0.8) * 5.0
    score = w @ np.sign(ids[large, 2]) / (4.0 + w.sum())
    return float(np.sign(score) * np.clip((abs(score) - 0.36) / 0.50, 0.0, 1.0))


def directional(rows, prior):
    if abs(prior) < 0.01:
        return rows
    results = []
    for c, t, d, j, z, q, p, scale in rows:
        odds = max(0.025, 1.0 + prior * np.sign(d))
        ratio = odds / max(0.025, (odds * q + (1.0 - q)))
        results.append((c, t, d, j, z, min(q * ratio, 1.0), np.minimum(1.0, ratio * p), scale))
    return results


def fuse(x, old, rows, prior=0.0, mix=0.86, add=0.35, boost=0.94, **kw):
    y, conf = apply(x, directional(rows, prior * boost), **kw)
    proposed = conf > 0
    out = old.copy()
    old_active = (old != x) & np.isfinite(x)
    # If the second posterior finds no positive evidence at a previously
    # selected point, shrink that update but retain the independent vote.
    onlyold = old_active & ~proposed
    out[onlyold] = x[onlyold] + add * (old[onlyold] - x[onlyold])
    out[proposed] += mix * (y[proposed] - old[proposed])
    return out
