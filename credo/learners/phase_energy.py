"""Resolve local clock changes with velocity coherence and a likelihood-ratio change point.

A phase discontinuity has two signs. Vote between them using how much better
the provisional offset explains innovations in independent reference channels.
"""

import numpy as np
from scipy.ndimage import uniform_filter1d
from credo.proposals.repair import spread, med
from .clock import signals
from .phase_prior import suggestion


def seams(u, step, lo=4, hi=48):
    # Compare signed energy of two adjacent velocity windows at a candidate phase.
    # Every integer lag in range competes. Silence and single-edge oscillations
    # are poor timing sensors.
    n = len(u)
    f = np.nan_to_num(np.arcsinh(np.diff(u) / step)).clip(-3, 3)
    energy = np.cumsum(np.r_[0.0, f * f])
    records = []
    for lag in range(lo, hi + 1):
        l = lag - 1
        mass = energy[l:-lag] - energy[: -lag - l] + energy[lag + l :] - energy[lag:-l]
        cross = np.cumsum(np.r_[0.0, f[:-lag] * f[lag:]])
        cv = 2 * (cross[l:] - cross[:-l])
        ids = np.flatnonzero((mass > 0.05 * l) & (cv > (0.978 if lag < 7 else 0.945) * mass))
        if not len(ids):
            continue
        for ii in range(0, len(ids), 4096):
            jj = ids[ii : ii + 4096]
            a = jj[:, None] + np.arange(lag)
            left = u[a]
            right = u[a + lag]
            var = np.var(left, 1) + np.var(right, 1)
            off = np.abs(np.mean(left - right, 1)) / np.sqrt(var + 0.04 * step**2)
            e = f[a[:, :l]] ** 2 + f[a[:, :l] + lag] ** 2
            eff = mass[jj] ** 2 / (e**2).sum(1)
            level = np.mean((left - right) ** 2, 1) / (var + 0.01 * step**2)
            ok = (
                (eff > (0.95 if lag == 2 else 1.38))
                & (var > 0.08 * step**2)
                & (off < 0.12)
                & (level < 0.045)
                & (eff >= l * 0.1)
            )
            if not ok.any():
                continue
            ind = jj[ok]
            coef = np.minimum(cv[ind] / mass[ind], 0.979)
            records.append(
                np.stack(
                    [
                        ind + lag,
                        np.full(len(ind), lag),
                        coef,
                        eff[ok],
                        np.maximum(off[ok], 0.048),
                        np.maximum(level[ok], 0.018),
                    ],
                    1,
                )
            )
    if not records:
        return np.empty((0, 6))
    return np.concatenate(records)


def counts(x):
    step = spread(np.diff(x, axis=0))
    a = []
    for c in range(x.shape[1]):
        ev = seams(x[:, c], step[c])
        a.append([len(ev), int(np.sum(ev[:, 1] < 7)), int(np.sum(ev[:, 1] >= 10))])
    return a


def state_vote(x, scale, horizon=65):
    a = np.nan_to_num((x - med(x)) / scale).clip(-5.0, 5.0)
    a -= uniform_filter1d(a, horizon, axis=0)
    a = np.arcsinh(a / np.maximum(0.015, spread(a)))
    a = (a - a.mean(0)) / np.maximum(0.05, a.std(0))
    cov = (a.T @ a) / len(a)
    prec = np.linalg.inv(cov + 0.055 * np.eye(a.shape[1]))
    beta = -prec / np.diag(prec)
    np.fill_diagonal(beta, 0.0)
    p = a @ beta
    p /= np.maximum(0.001, p.std(0))
    return a.clip(-3, 3), p.clip(-3, 3), np.mean(p * a, 0)


def oriented(u, c, events, views, step, scale, reverse, span=480):
    n = len(u)
    q = events.copy()
    if reverse:
        q[:, 0] = n - q[:, 0]
        u = u[::-1]
    starts = q[:, 0].astype(int)
    lags = q[:, 1].astype(int)
    # Orient each seam so that we look for the preceding independent boundary.
    # Predictor amplitudes are estimated with the target channel held out.
    votes = []
    for j, (a, b, rho) in enumerate(views):
        obs, pred = a[:, c], b[:, c]
        if reverse:
            if j < 2:
                obs, pred = -np.roll(obs[::-1], 1), -np.roll(pred[::-1], 1)
            else:
                obs, pred = obs[::-1], pred[::-1]
        votes.append((obs, pred, np.clip(rho[c], 0.01, 0.92)))
    dx = np.diff(u, prepend=u[:1])
    impulse = np.nan_to_num(abs(dx) / step)
    local = np.sqrt(uniform_filter1d(np.minimum(impulse, 3.0) ** 2, 61).clip(0.06, 9.0))
    ready = (starts > lags + 14) & (starts < n - 1)
    idx = np.flatnonzero(ready)
    for pos in range(0, len(idx), 192):
        jj = idx[pos : pos + 192]
        t = starts[jj, None]
        k = lags[jj, None]
        j = np.arange(1, span + 1)[None, :]
        s = (t - k - j).clip(min=1)
        inside = (s > 1) & (j >= 10)
        shifted = s + k

        # Moving from the seam back to the alternative transition, accumulate
        # the improvement in the conditional Gaussian prediction residual.
        def accumulate(a):
            return np.cumsum(a, axis=1, dtype=float) - a

        ll = 0.0
        quality = []
        for num, (obs, pred, rho) in enumerate(votes):
            new = obs[s]
            old = obs[shifted]
            ref = pred[shifted]

            def cos(u, v):
                return accumulate(u * v) / np.sqrt(
                    np.maximum(0.1, accumulate(u * u) * accumulate(v * v))
                )

            before = cos(ref, old)
            after = cos(ref, new)
            ratio = rho / max(0.24, 1.0 - rho * rho)
            incr = ((new - old) * ref - 0.5 * rho * (new * new - old * old)).clip(-5, 5)
            cum = accumulate(incr)
            amount = cum / np.sqrt(j)
            quality.extend([before, after, after - before, amount])
            ll = ll + ratio * cum * (1.0, 0.32, 0.12)[num]
        jump = np.log1p(np.minimum(40, impulse[s] / local[s]))
        # Look for a transition unlikely at the ordinary rate of change.
        energy = ll - 0.009 * j
        choice = [energy + 3.8 * jump, energy * 0.24 + 6.0 * jump, energy + 0.7 * jump]
        rr = np.arange(len(jj))
        chosen = []
        for score in choice:
            a = np.argmax(np.where(inside, score, -1.0e6), axis=1)
            use = inside[rr, a]
            for prior in chosen:
                use &= np.abs(a - prior) > 5
            chosen.append(a)
            row = rr[use]
            col = a[use]
            if not len(row):
                continue
            features = np.stack(
                [view[row, col] for view in quality]
                + [
                    ll[row, col] / np.sqrt(col + 1),
                    jump[row, col],
                    np.max(np.where(inside, jump, 0), axis=1)[row] - jump[row, col],
                    np.max(np.where(inside, energy, -1.0e6), axis=1)[row] / np.sqrt(span),
                    np.max(np.where(inside, energy, -1.0e6), axis=1)[row] - energy[row, col],
                ],
                1,
            )
            for i, r in enumerate(row):
                cur = jj[r]
                a, b, d = int(s[r, col[i]]), int(t[r, 0]), -int(k[r, 0])
                if reverse:
                    a, b, d = n - b, n - a, -d
                yield cur, a, b, d, features[i]


def enrich(x, scale=None, short=False):
    n, C = x.shape
    if scale is None:
        scale = spread(x)
    step = spread(np.diff(x, axis=0))
    votes = [signals(x), signals(x, 4), state_vote(x, scale)]
    positions = []
    features = []
    for c in range(C):
        u = x[:, c]
        q = seams(u, step[c], 2, 3) if short else seams(u, step[c])
        if short:
            # A single repeated increment is uninformative on highly periodic channels.
            q = q[(q[:, 4] < 0.076) & (q[:, 5] < 0.034)] if len(q) else q
            if len(q) > max(85, len(u) // 400):
                continue
        if not len(q):
            continue
        intensity = np.bincount(q[:, 1].astype(int), minlength=49) / len(u)
        block = np.bincount(q[:, 0].astype(int), minlength=n)
        crowd = np.cumsum(np.r_[0, block])
        if len(q) > 9000:
            q = q[np.argsort(-(q[:, 3] / np.sqrt(q[:, 1])))[:9000]]
        movement = step[c] / scale[c]
        stationary = np.mean(np.diff(u) == 0)
        base = [movement, stationary, *[r[c] for a, p, r in votes]]

        def coef(z, k):
            if len(z) < k + 3:
                return 0.0
            return 2 * np.dot(z[:-k], z[k:]) / max(0.01, np.sum(z[:-k] ** 2 + z[k:] ** 2))

        raw = np.diff(u, prepend=u[:1])
        v = np.nan_to_num(np.arcsinh(raw / step[c])).clip(-4, 4)
        props = {}
        for reverse in [False, True]:
            for ix, a, b, d, h in oriented(u, c, q, votes, step[c], scale[c], reverse):
                if a < 1 or b >= n or b - a <= abs(d) + 10:
                    continue
                t = int(q[ix, 0])
                k = abs(d)
                if ix not in props:
                    left = v[max(0, t - k * 4) : t - k]
                    right = v[t + k : min(n, t + k * 4)]
                    part = v[t - k + 1 : t]
                    bg = max(coef(left, k), coef(right, k))
                    context = np.r_[left, right]
                    adjacent = abs(v[t])
                    slope = np.std(part)
                    scale0 = np.std(context)
                    extra = crowd[min(n, t + 60)] - crowd[max(0, t - 60)] - 1
                    props[ix] = [
                        *base,
                        *q[ix, 2:],
                        q[ix, 3] / (k - 1),
                        bg,
                        abs(np.mean(part)),
                        slope,
                        np.mean(abs(part) > 0.2),
                        np.mean(part[:-1] * part[1:] < 0) if len(part) > 1 else 0.0,
                        np.mean(np.abs(part)),
                        np.max(abs(part)),
                        scale0,
                        np.mean(abs(context) > 0.2),
                        adjacent,
                        adjacent / max(0.1, slope),
                        adjacent / max(0.1, scale0),
                        intensity[k],
                        extra,
                    ]
                i = slice(max(a, a - d), min(b, b - d))
                old = u[i]
                new = u[i.start + d : i.stop + d]
                diff = (new - old) / step[c]
                valid = np.isfinite(diff)
                if valid.mean() < 0.90:
                    continue
                delta = diff[valid]
                change = np.mean(abs(delta))
                if change < 0.20:
                    continue
                # Compare the proposed gap with the surrounding movement without
                # using a benchmark-specific duration, location or lag label.
                a0 = a if d < 0 else b
                flanks = np.r_[v[max(0, a0 - 20) : a0], v[a0 + 1 : a0 + 21]]
                flank_spread = np.std(flanks)
                trans = abs(v[a0])
                local = [
                    trans,
                    flank_spread,
                    trans / max(0.15, flank_spread),
                    np.mean(abs(flanks) > 0.2),
                    change,
                    change * movement,
                    abs(np.mean(delta)) / change,
                    np.std(delta) / change,
                    np.mean(abs(delta) > 0.4),
                    np.max(abs(delta)) / change,
                ]
                positions.append((c, a, b, d))
                features.append([*props[ix], *h, *local])
    return np.asarray(positions, dtype=int).reshape(-1, 4), np.asarray(features, dtype=np.float32)


def estimate(features, models):
    if not len(features):
        return np.array([])
    return np.mean([m.predict(features, thread_count=1) for m in models], axis=0)


def choose(positions, scores, threshold=0.36, strong=0.76, votes=3, channels=2):
    accepted = []
    for idx in np.argsort(-scores):
        if scores[idx] < threshold:
            break
        c, a, b, d = positions[idx]
        if any(c == ch and a < r and b > l for i, ch, l, r in accepted):
            continue
        accepted.append((idx, c, a, b))
    peaks = [c for i, c, a, b in accepted if scores[i] >= strong]
    if len(peaks) < votes or len(set(peaks)) < channels:
        return []
    return [r[0] for r in accepted]


def project(x, y, flags, scale, positions, scores, adaptive=True, power=1.0, limit=0.2, **kwargs):
    ids = choose(positions, scores, **kwargs)
    if not ids:
        return dict(events=0, points=0)
    unit = np.minimum(scale, 1.6 * spread(np.diff(x, axis=0))) if adaptive else scale
    events = 0
    points = 0
    for idx in ids:
        c, a, b, d = positions[idx]
        alpha = min(1.0, scores[idx]) ** power
        target = suggestion(x[:, c], a, b, d)
        raw = x[a:b, c]
        ok = np.isfinite(raw) & np.isfinite(target)
        delta = alpha * (target[ok] - raw[ok])
        if not len(delta) or np.mean(abs(delta)) < limit * unit[c]:
            continue
        j = np.flatnonzero(ok) + a
        y[j, c] = raw[ok] + delta
        flags[j, c] = y[j, c] != raw[ok]
        events += 1
        points += len(delta)
    return dict(events=events, points=points)


def models(folder, prefix="pooled"):
    from catboost import CatBoostRegressor

    return [
        CatBoostRegressor().load_model(str(folder / (prefix + str(seed) + ".cbm")))
        for seed in (193, 2609)
    ]


def correct(ev, y, flags, folder, **kw):
    from . import extent

    pos, spec = enrich(ev.x, ev.s)
    q = estimate(spec, models(folder, "dynamics"))
    # Ambiguous two to three sample delays alone cannot activate this agent.
    if not choose(pos, q):
        return dict(events=0, points=0)
    short_pos, short_spec = enrich(ev.x, ev.s, short=True)
    minor = estimate(short_spec, models(folder, "minor"))
    pos = np.r_[pos, short_pos]
    q = np.r_[q, minor]
    events = extent.features(ev.x, ev.s, pos, q)
    posterior = extent.calibrated(events, models(folder, "edge"))
    return extent.project(
        ev.x,
        y,
        flags,
        ev.s,
        pos,
        q,
        events,
        posterior,
        edges=False,
        cdf=0.0,
        blend=0.80,
        **kw,
    )
