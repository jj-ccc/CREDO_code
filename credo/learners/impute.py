"""Select fallback projections on synthetic gaps according to their channel and horizon."""

import numpy as np
from .spectrum import Field, linear
from .gap import impute
from credo.manifold.part_c2 import selfcheck_common as sc
from credo.manifold.pipeline import run_id_of


def horizons(mask):
    t = np.arange(len(mask))[:, None]
    lo = np.maximum.accumulate(np.where(mask, -1, t), axis=0)
    hi = np.minimum.accumulate(np.where(mask, len(mask), t)[::-1], axis=0)[::-1]
    return hi - lo - 1


def bank(z):
    yield linear(z)
    yield impute(z)
    for win, reg in [(512, 0.10), (256, 0.5), (256, 1.0)]:
        yield Field(z, win, reg).predict(z)


def prepare(ev):
    x = ev.x
    hide = ~np.isfinite(x)
    z = (x - ev.m) / ev.s
    trials = sc.plan(x, ~hide, "hole", run_id_of(x) + "|conditional", n_per=132)
    cal = np.zeros_like(hide)
    for f in trials:
        cal[f.s : f.e, f.c] = True
    where = cal & ~hide
    case = np.where(where, np.nan, z)
    cv = np.stack([p[where] for p in bank(case)], axis=1)
    real = np.stack([p[hide] for p in bank(z)], axis=1)
    idx, c = np.where(where)
    lengths = horizons(~np.isfinite(case))[where]
    return dict(
        cv=cv,
        ref=z[where],
        ch=c,
        lens=lengths,
        real=real,
        chan=np.where(hide)[1],
        length=horizons(hide)[hide],
    )


def combine(
    data,
    nchan,
    bylen=True,
    ridge=0.04,
    power=6.0,
    method="avg",
    clip=8.0,
    gate=1.0,
    fast=False,
):
    cv = data["cv"]
    real = data["real"]
    d = cv - data["ref"][:, None]
    group = lambda v: np.searchsorted([6, 32], v) if bylen else np.zeros_like(v)
    strata = group(data["lens"])
    b = group(data["length"])
    K = cv.shape[1]
    weights = np.zeros_like(real)
    for c in range(nchan):
        val = data["ch"] == c
        err = np.clip(d[val], -clip, clip)
        S = err.T @ err / max(1, len(err))
        for bucket in range(3 if bylen else 1):
            sel = (data["chan"] == c) & (b == bucket)
            if not sel.any():
                continue
            sub = err[strata[val] == bucket]
            U = (sub.T @ sub + 120 * S) / (120 + len(sub))
            vv = np.diag(U)
            w = np.zeros(K)
            if not len(err) or vv[0] < 1.0e-12 or vv[1:].min() > vv[0] * gate:
                w[0] = 1.0
            elif method == "min":
                w[vv.argmin()] = 1.0
            elif method == "regress":
                a = np.linalg.solve(U + np.eye(K) * ridge * vv[0], np.ones(K))
                w = a.clip(-0.04 * max(0.01, a.max()), None)
                w /= w.sum()
            else:
                w = (np.maximum(vv, 1.0e-12) / max(vv[0], 1.0e-12)) ** (-power)
                w /= w.sum()
            weights[sel] = w
    return np.sum(weights * real, axis=1)


def review(ev, y, f, data=None, **opts):
    hide = ~np.isfinite(ev.x)
    if not hide.any():
        return 0
    if data is None:
        data = prepare(ev)
    z = combine(data, y.shape[1], **opts)
    c = data["chan"]
    y[hide] = ev.m[c] + z * ev.s[c]
    f[hide] = True
    return int(hide.sum())
