"""Conditional correction of Gaussian gap predictions under non-Gaussian activity.

A two-way blocked fit estimates the remaining conditional bias by hiding
independent segments with the common hole seeder. The regressor sees slopes,
residuals, boundary geometry and neighboring activity, with no calendar labels.
"""

from scipy.ndimage import uniform_filter1d
import numpy as np
from . import impute
from .spectrum import linear, Field
from credo.manifold.pipeline import run_id_of
from credo.manifold.part_c2 import selfcheck_common as sc


def artificial(ev, i):
    x = ev.x
    h = np.zeros_like(x, bool)
    key = run_id_of(x) + "|" + ("conditional" if not i else f"interval{i}")
    for f in sc.plan(x, np.isfinite(x), "hole", key, n_per=132):
        h[f.s : f.e, f.c] = True
    return h & np.isfinite(x)


def sample(ev, field, where, index):
    normalized = (ev.x - ev.m) / ev.s
    ty, ch = np.where(where)
    context = normalized.copy()
    context[where] = np.nan
    visible = np.isfinite(context)
    smooth = linear(context)
    projection = smooth.copy()
    projection[where] = field
    x = projection.clip(-12, 12)
    dimensions = x.shape[1]
    obs = np.arange(len(x))
    col = []
    order = []
    for c in range(dimensions):
        m = ch == c
        idx = ty[m]
        if not len(idx):
            continue
        order.append(np.flatnonzero(m))
        keep = visible[:, c]
        left = np.maximum.accumulate(np.where(keep, obs, 0))[idx]
        right = np.minimum.accumulate(np.where(keep, obs, len(x) - 1)[::-1])[::-1][idx]
        v = x[:, c]
        lin = smooth[idx, c].clip(-10, 10)
        a = v[left]
        b = v[right]
        u = idx - left
        r = right - idx
        frac = u / np.maximum(1, u + r)
        data = [u, r, frac, u + r, a, b, b - a, abs(b - a), v[idx], v[idx] - lin]

        def at(pos):
            return v[np.clip(pos, 0, len(v) - 1)]

        for offset in [1, 2, 4, 8, 12, 16, 24, 36, 48, 60]:
            data.extend(
                [
                    at(idx - offset) - v[idx],
                    at(idx + offset) - v[idx],
                    at(left - offset) - a,
                    at(right + offset) - b,
                ]
            )
        for k in [7, 15, 31, 61, 141, 343]:
            mass = uniform_filter1d(keep.astype(float), k)
            level = uniform_filter1d(v * keep, k) / mass.clip(1e-6)
            power = uniform_filter1d(v * v * keep, k) / mass.clip(1e-6)
            sd = np.sqrt(np.maximum(0.0, power - level * level))
            level = np.where(mass > 0.0, level, v)
            l = np.maximum(0, left - k // 2)
            h = np.minimum(len(v) - 1, right + k // 2)
            data.extend(
                [
                    level[l] - v[idx],
                    level[h] - v[idx],
                    level[idx] - v[idx],
                    sd[l],
                    sd[h],
                    sd[idx],
                ]
            )
        dv = np.diff(v, prepend=v[0])
        sd = np.nanmedian(abs(dv[keep]))
        edges = abs(dv) > np.nanquantile(abs(dv[keep]), 0.84)
        # Estimate characteristic time scales from second differences only;
        # no target values inside the hidden interval enter this observation.
        motion = (dv - dv.mean()).clip(-4, 4)
        ac = np.fft.irfft(abs(np.fft.rfft(motion, 2 * len(v))) ** 2)[:128]
        ranks = np.argsort(-ac[3:])[:4] + 3
        for lag in ranks:
            data.extend([at(idx - lag) - v[idx], at(idx + lag) - v[idx]])
        for period in (9, 21, 45):
            amp = uniform_filter1d(np.minimum(abs(dv), 4), period)
            freq = uniform_filter1d(edges.astype(float), period)
            data.extend([amp[left], amp[right], freq[left], freq[right]])
        stats = [
            sd,
            np.mean(np.abs(dv[keep]) < 0.01),
            *np.percentile(v[keep], [1, 10, 30, 70, 90, 99]),
        ]
        data.extend(np.full(len(idx), stat) for stat in stats)
        col.append(np.stack(data, 1))
    take = np.argsort(np.concatenate(order))
    return dict(
        features=np.concatenate(col)[take].astype(np.float32),
        time=ty,
        ch=ch,
        base=field,
        target=normalized[where],
    )


def design(ev, bank, i):
    if i == 0:
        loc = ~np.isfinite(ev.x)
        actual = sample(ev, impute.combine(bank, len(ev.s), method="regress"), loc, 0)
        cv = artificial(ev, i)
        data = dict(bank, real=bank["cv"], chan=bank["ch"], length=bank["lens"])
        return sample(ev, impute.combine(data, len(ev.s), method="regress"), cv, 0), actual
    cv = artificial(ev, i)
    z = np.where(cv, np.nan, (ev.x - ev.m) / ev.s)
    data = dict(
        bank,
        real=np.stack([y[cv] for y in impute.bank(z)], 1),
        chan=np.where(cv)[1],
        length=impute.horizons(~np.isfinite(z))[cv],
    )
    return sample(ev, impute.combine(data, len(ev.s), method="regress"), cv, i), None


def predict(train, target, depth=5, n=240, peers=True, clip=2.0, solo=False, power=0.5, seed=881):
    from catboost import CatBoostRegressor

    data = {k: np.concatenate([item[k] for item in train]) for k in train[0]}
    bt = data["base"]
    response = (data["target"] - bt).clip(-clip, clip)
    features = data["features"]
    support = features[:, 3]
    weights = (10.0 / np.maximum(support, 6)) ** power
    x = target["features"]
    result = target["base"].copy()
    for split in [0, 1]:
        fit = data["time"] // 1536 % 2 != split
        test = target["time"] // 1536 % 2 == split
        for c in np.unique(target["ch"]) if solo else [None]:
            train0 = fit if c is None else fit & (data["ch"] == c)
            test0 = test if c is None else test & (target["ch"] == c)
            if not test0.any() or train0.sum() < 128:
                continue
            model = CatBoostRegressor(
                iterations=n,
                depth=depth,
                learning_rate=0.07,
                l2_leaf_reg=5,
                thread_count=2,
                verbose=False,
                random_seed=seed + split,
                allow_writing_files=False,
            )
            model.fit(features[train0], response[train0], sample_weight=weights[train0])
            result[test0] += model.predict(x[test0], thread_count=1)
    return result


def calibrated(ev, bank, ntrain=4):
    if bank is None:
        bank = impute.prepare(ev)
    first, real = design(ev, bank, 0)
    models = [first, *[design(ev, bank, i)[0] for i in range(1, ntrain)]]
    field = predict(models, real, clip=0.7)
    ch = real["ch"]
    return ev.m[ch] + field * ev.s[ch]
