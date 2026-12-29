"""Short phase changes in signals with recurrent states.

First locate possible discontinuities in velocity. Then evaluate local coherence on both sides
with a target-independent reference for each channel. The features are symmetric in time.
"""

import numpy as np
from scipy.ndimage import uniform_filter1d
from credo.proposals.repair import spread
from credo.learners import phase_energy as pe, clock
from credo.learners.spectrum import linear


def ridge(a, z, reg=0.12, context=0):
    """Predict a high-pass feature from all other sensors, in a few neighboring time bins."""
    n, c = a.shape
    feature = np.column_stack([np.roll(z, i, axis=0) for i in range(-context, 1 + context)])
    gram = feature.T @ feature / n
    link = feature.T @ a / n
    coef = np.zeros_like(link)
    for j in range(c):
        keep = np.flatnonzero(np.arange(feature.shape[1]) % c != j)
        block = gram[keep[:, None], keep]
        beta = np.linalg.solve(block + np.diag(reg * np.maximum(0.05, np.diag(block))), link[keep, j])
        coef[keep, j] = beta
    y = feature @ coef
    pred = (y - y.mean(0)) / np.maximum(0.02, y.std(0))
    return a, pred, np.mean(a * pred, 0)


def references(x, s):
    views = [clock.signals(x), clock.signals(x, 4), pe.state_vote(x, s)]
    z = linear(x)
    w = spread(np.diff(z, axis=0))
    diff = np.diff(z, axis=0, prepend=z[:1])
    velocity = np.arcsinh(diff / w).clip(-3.0, 3.0)

    def std(u):
        return (u - u.mean(0)) / np.maximum(0.015, u.std(0))

    v = std(velocity)
    h = abs(v)
    activity = std(h - uniform_filter1d(h, 19, axis=0))
    views.extend([ridge(v, v, context=2), ridge(activity, activity, context=1)])
    return views


def possible(u, step, lo=2, hi=36):
    a = pe.seams(u, step, lo, hi)
    if not len(a):
        return a
    # A close phase match is less surprising on an intermittent, repeating signal.
    # Keep uncertain hypotheses for the multichannel likelihood model.
    t, k = a[:, :2].T.astype(int)
    d = np.arange(hi)
    left = (t[:, None] - k[:, None] + d).clip(0, len(u) - 1)
    right = (t[:, None] + d).clip(0, len(u) - 1)
    active = d < k[:, None]
    z = np.where(active, u[left] - u[right], 0.0) / step
    disagreement = np.sqrt(np.sum(z * z, axis=1) / k)
    # A tolerance in natural increment units, independent of the recording precision.
    keep = disagreement < 0.08
    return np.column_stack([a[keep], np.clip(disagreement[keep], 0.025, 0.08)])


def directed(u, step, scale, seams, refs, c, rev):
    n = len(u)
    if rev:
        u = u[::-1]
    i = seams[:, 0].astype(int)
    j = seams[:, 1].astype(int)
    b = n - i if rev else i
    valid = (b >= j + 8) & (b < n - 1)
    i, j, b = i[valid], j[valid], b[valid]
    if not len(i):
        return None
    ids = np.c_[np.full(len(i), c), i, j if rev else -j]
    # Evaluate features at the boundary and on both sides of the joint.
    density = np.bincount(seams[:, 1].astype(int), minlength=37)
    span = max(32, n // 80)
    mass = np.bincount(seams[:, 0].astype(int), minlength=n)
    local = uniform_filter1d(mass.astype(float), 2 * span + 1, mode="nearest")
    v = np.nan_to_num(np.diff(u, prepend=u[:1]) / step)
    raw = np.arcsinh(v).clip(-3.5, 3.5)
    sd = np.sqrt(uniform_filter1d(raw * raw, 79).clip(0.02, 8.0))
    amp = abs(raw)
    peak = np.max(
        np.where(
            np.arange(36) < j[:, None],
            amp[(b[:, None] + np.arange(36)).clip(0, n - 1)],
            0.0,
        ),
        1,
    )
    p = np.arange(n)

    def cycle(a):
        if n < 256:
            return 1, 0.0
        values = np.array([(a[k:] * a[:-k]).mean() for k in range(2, 49)])
        k = values.argmax() + 2
        return k, values[k - 2] / (np.mean(a * a) + 0.001)

    k, freq = cycle(raw)
    global_stats = [
        np.mean(amp < 0.01),
        step / scale,
        np.mean(amp),
        np.mean(raw**2),
        np.mean(amp > 2.0),
        freq,
    ]
    z = seams[valid]
    summary = [
        *[(np.full(len(b), f)) for f in global_stats],
        np.log1p(1000 * density[j] / n),
        np.log1p(1000 * local[i]),
        z[:, 3] / (j - 1),
        z[:, 4],
        z[:, 5],
        z[:, 6],
        z[:, 2],
        peak,
        sd[b],
        peak / sd[b],
        np.abs(raw[b]),
        np.abs(raw[b - j]),
        np.sqrt(j),
        np.minimum(1.0, j / k),
    ]
    prev = np.roll(raw, k)
    future = np.roll(raw, -k)
    q = (raw - prev) ** 2
    data = [
        raw * raw,
        amp,
        raw * prev,
        raw * future,
        (amp < 0.02).astype(float),
        amp**0.5,
        abs(raw / sd),
        q,
    ]
    slots = [
        (-160, -16),
        (3, 36),
        (6, 80),
        (6, 154),
        (6, 274),
        (6, 428),
        (160, 378),
        (289, 520),
    ]

    def bounds(jump):
        # Negative distances are outside the putative shifted segment.
        lo = (b[:, None] - np.array([v[1] for v in slots]) - jump).clip(0, n)
        hi = (b[:, None] - np.array([v[0] for v in slots]) - jump).clip(0, n)
        return lo, hi, np.maximum(hi - lo, 1)

    low, high, width = bounds(0)
    low2, high2, _ = bounds(j[:, None])

    def avg(v, other=False):
        prefix = np.cumsum(np.r_[0.0, v], dtype=np.float64)
        a, h = (low2, high2) if other else (low, high)
        return (prefix[h] - prefix[a]) / width

    for v in data:
        summary.extend(avg(v)[:, [0, 1, 3, 5]].T)
    # Avoid building dense channel x time x delay matrices for all offsets.
    for ri, (y, pred, rho) in enumerate(refs):
        w = y[:, c]
        p = pred[:, c]
        if rev:
            w, p = w[::-1], p[::-1]
            if ri != 2:
                w, p = np.roll(w, 1), np.roll(p, 1)
        w = w.clip(-4, 4)
        p = p.clip(-4, 4)
        power = avg(w * w)
        widthp = avg(p * p)
        base = avg(w * p) / np.sqrt(0.004 + power * widthp)
        moved = avg(w * w, True)
        gain = np.zeros_like(power)
        for offset in np.unique(j):
            sel = j == offset
            cor = np.multiply(np.roll(w, int(offset)), p)
            pref = np.cumsum(np.r_[0.0, cor], dtype=np.float64)
            gain[sel] = (pref[high[sel]] - pref[low[sel]]) / width[sel]
        cand = gain / np.sqrt(0.004 + moved * widthp)
        change = cand - base
        summary.extend(
            [
                np.full(len(b), rho[c]),
                *base[:, [0, 2, 4, 7]].T,
                *cand[:, [0, 2, 4, 7]].T,
                *change.T,
                np.max(change[:, 1:6], axis=1),
                np.max(change[:, 1:6] - change[:, 0, None], axis=1),
            ]
        )
    return ids, np.nan_to_num(np.column_stack(summary)).astype("f")


def candidates(x, s=None, hi=36):
    if s is None:
        s = spread(x)
    refs = references(x, s)
    step = spread(np.diff(x, axis=0))
    site = []
    features = []
    for c in range(x.shape[1]):
        rows = possible(x[:, c], step[c], hi=hi)
        if not len(rows):
            continue
        for rev in (False, True):
            d = directed(x[:, c], step[c], s[c], rows, refs, c, rev)
            if d is None:
                continue
            tag, f = d
            site.append(tag)
            features.append(f)
    if not site:
        return np.empty((0, 3), dtype=int), np.empty((0, 0), "f")
    return np.concatenate(site), np.concatenate(features)


def oriented_features(ids, h, mode):
    if mode == "basic":
        return h
    pairs = {(c, b, k): i for i, (c, b, k) in enumerate(ids.tolist())}
    opposite = np.array([pairs.get((c, b, -k), i) for i, (c, b, k) in enumerate(ids.tolist())], int)
    # Compare improvement in the two possible time directions at each site.
    select = np.concatenate([52 + j * 19 + np.arange(9, 19) for j in range(5)])
    ix = (
        np.r_[np.arange(18), np.arange(20, h.shape[1])]
        if mode in ("stable", "varied")
        else np.arange(h.shape[1])
    )
    return np.column_stack([h[:, ix], h[:, select] - h[opposite][:, select]])


def probability(ids, h, models, mode, threads=1):
    if not len(ids):
        return np.empty(0)
    z = oriented_features(ids, h, mode)
    pred = np.zeros(len(ids))
    for k, model in enumerate(models):
        active = ids[:, 1] // 2048 % 2 == k
        if active.any():
            pred[active] = model.predict_proba(z[active], thread_count=threads)[:, 1]
    return pred
