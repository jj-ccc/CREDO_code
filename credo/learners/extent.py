"""Recover uncertain time-alignment boundaries using the conditional velocity of peers."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from credo.proposals.repair import spread
from credo.learners import phase_energy as pe
from credo.learners.clock import signals


def features(x, scale, positions, q):
    selected = pe.choose(positions, q)
    if not selected:
        return []
    votes = [signals(x), signals(x, 4), pe.state_vote(x, scale)]
    step = spread(np.diff(x, axis=0))
    n = len(x)
    events = []
    cache = {}
    for idx in selected:
        c, a, b, d = positions[idx]
        neighbors = [(l, r) for ch, l, r, k in positions[selected] if ch == c and (a != l or b != r)]
        rev = d > 0
        if rev:
            a, b = n - b, n - a
            neighbors = [(n - r, n - l) for l, r in neighbors]
        key = (c, rev)
        if key not in cache:
            u = x[:, c][::-1] if rev else x[:, c]
            raw = np.diff(u, prepend=u[:1])
            v = np.nan_to_num(np.arcsinh(raw / step[c])).clip(-4, 4)
            sd = np.sqrt(uniform_filter1d(v * v, 61).clip(0.03, 9))
            view = []
            for j, (obs, pred, conf) in enumerate(votes):
                s = obs[:, c]
                p = pred[:, c]
                if rev:
                    if j < 2:
                        s, p = -np.roll(s[::-1], 1), -np.roll(p[::-1], 1)
                    else:
                        s, p = s[::-1], p[::-1]
                view.append((s, p, conf[c]))
            cache[key] = u, v, sd, view
        u, v, sd, view = cache[key]
        lag = abs(d)
        lower = max([1, a - 176] + [(r + a) // 2 for l, r in neighbors if r <= a])
        t = np.arange(lower + lag, b)
        prev = t - lag
        delta = (u[prev] - u[t]) / step[c]

        def fixed(v):
            return np.full(len(t), v)

        origin = t - (a + lag)
        feats = [
            fixed(q[idx]),
            fixed(step[c] / scale[c]),
            fixed(np.log1p(lag)),
            np.tanh(origin / 20.0),
            np.sign(origin) * np.minimum(abs(origin), 96),
            np.arcsinh(abs(delta)),
            np.arcsinh(delta),
            abs(v[prev]),
            abs(v[t]),
            sd[prev],
            sd[t],
            abs(v[prev]) / sd[prev],
            abs(v[t]) / sd[t],
        ]

        def average(z, k):
            p = np.cumsum(np.r_[0.0, np.nan_to_num(z)])
            j = np.arange(len(t))
            r = np.minimum(len(j), j + k)
            l = np.maximum(0, j - k)
            return (p[j] - p[l]) / np.maximum(1, j - l), (p[r] - p[j]) / np.maximum(1, r - j)

        def geometry(y):
            for span in [9, 36, 96]:
                before, after = average(y, span)
                feats.extend([before, after, before - after])

        geometry(np.arcsinh(abs(delta)))
        geometry(np.minimum(abs(v[prev]) / sd[prev], 6))
        for i, (obs, pred, rho) in enumerate(view):
            z, y, ref = obs[prev], obs[t], pred[t]
            earlier = pred[prev]
            feats.extend([fixed(rho), z, y, ref, earlier, (z - y) * ref, z * earlier])
            geometry((z - y) * ref - 0.5 * rho * (z * z - y * y))
            geometry(abs(ref - rho * y) - abs(ref - rho * z))
            if i == 0:
                geometry((z * ref).clip(-3, 3))
        events.append((idx, c, a, b, lag, t, rev, np.stack(feats, 1).astype("float32")))
    return events


def samples(original, xf, scale, positions, q, stride=3):
    rows = []
    for idx, c, a, b, k, t, rev, feats in features(xf, scale, positions, q):
        x, z = xf[:, c], original[:, c]
        if rev:
            x, z = x[::-1], z[::-1]
        delta = (x[t - k] - x[t]) / scale[c]
        desired = (z[t] - x[t]) / scale[c]
        score = np.clip(desired * delta / np.maximum(1.0e-9, delta**2), -0.15, 1.05)
        use = np.isfinite(score) & (abs(delta) > 0.0005)
        use &= np.arange(len(t)) % stride == idx % stride
        rows.append(
            np.column_stack([score[use], np.minimum(5, abs(delta[use])), feats[use]]).astype("float32")
        )
    return np.concatenate(rows) if rows else None


def calibrated(events, models):
    if not events:
        return {}
    allfeatures = np.concatenate([event[-1] for event in events], axis=0)
    y = pe.estimate(allfeatures, models)
    bounds = np.cumsum([len(event[-1]) for event in events])
    return dict(zip([event[0] for event in events], np.split(y, bounds[:-1])))


def monotone(p):
    # Estimate a CDF on the unknown transition using pooled adjacent violators.
    low = []
    length = []
    for v in p:
        low.append(float(v))
        length.append(1)
        while len(low) > 1 and low[-1] < low[-2]:
            a, b = low.pop(), low.pop()
            i, j = length.pop(), length.pop()
            low.append((a * i + b * j) / (i + j))
            length.append(i + j)
    return np.repeat(low, length)


def project(
    x,
    y,
    f,
    scale,
    positions,
    q,
    events,
    pred,
    blend=0.8,
    cdf=0.75,
    edges=True,
    limit=0.2,
):
    if not events:
        return dict(events=0, points=0)
    unit = np.minimum(scale, 1.6 * spread(np.diff(x, axis=0)))
    count = points = 0
    for idx, c, a, b, k, t, rev, feats in events:
        x0 = x[:, c]
        raw = x0[::-1] if rev else x0
        old = pe.suggestion(raw, a, b, -k)
        old_delta = (old - raw[a:b]) * min(1.0, q[idx])
        start = t[0] - k
        d = np.zeros(b - start)
        pp = pred[idx].clip(0, 1)
        smooth = monotone(pp)
        prob = (1 - cdf) * pp + cdf * smooth
        d[k:] = prob * (raw[t - k] - raw[t])
        if edges:
            # Marginalize the missing bridge over plausible transition times.
            masses = np.diff(np.r_[0.0, smooth])
            ids = np.flatnonzero(masses > 0.001)
            ss = t[ids] - k
            dt = np.arange(k)
            frac = (dt + 1) / (k + 1.0)
            alt = raw[ss - 1, None] * (1 - frac) + raw[ss, None] * frac
            w = ss[:, None] + dt
            val = masses[ids, None] * (alt - raw[w])
            np.add.at(d, w - start, np.nan_to_num(val))
        d *= blend
        d[a - start :] += (1 - blend) * old_delta
        ok = np.isfinite(d) & (abs(d) > 0.012 * unit[c])
        if not ok.any() or np.mean(abs(d[ok])) < limit * unit[c]:
            continue
        z = np.flatnonzero(ok)
        h = z + start
        dest = len(x0) - 1 - h if rev else h
        y[dest, c] = raw[h] + d[z]
        f[dest, c] = y[dest, c] != x[dest, c]
        count += 1
        points += len(z)
    return dict(events=int(count), points=int(points))
