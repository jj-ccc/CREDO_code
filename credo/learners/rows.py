"""Multivariate innovation test on the row-manifold branch."""

import numpy as np
from .spectrum import linear, Field
from credo.proposals.repair import med


def context(x, mask):
    # A separate interpolation at every row, always leaving the row out.
    n = len(x)
    t = np.arange(n)
    left = np.maximum.accumulate(np.where(mask, -1, t))
    right = np.minimum.accumulate(np.where(mask, n, t)[::-1])[::-1]
    a = np.r_[-1, left[:-1]]
    b = np.r_[right[1:], n]
    l = np.where(a < 0, b, a).clip(0, n - 1)
    r = np.where(b == n, a, b).clip(0, n - 1)
    return x[l] + (x[r] - x[l]) * ((t - l) / np.maximum(1, r - l))[:, None]


def scores(ev, y):
    if not hasattr(ev, "rowstats"):
        x = ev.x
        w = np.any(x != y, axis=1)
        if w.sum() < 32 or (~w).sum() < 256:
            return None
        bridge = context(x, w)
        sig = np.maximum(1.0e-10, 1.4826 * med(abs((x - bridge)[w])))
        pair = ~(w[1:] | w[:-1])
        dx = abs(np.diff(x, axis=0)[pair])
        # Flat channels are highly informative for a row-wide abruption.
        mob = med(dx) / sig
        z = (x - bridge) / sig
        coh = np.std(z, axis=1)
        mag = np.sqrt(np.mean(z * z, axis=1))
        q1, md, q3 = np.quantile(abs(z), [0.25, 0.5, 0.75], axis=1)
        ev.rowstats = w, sig, mob, z, mag, coh, q1, md, q3, bridge
    return ev.rowstats


def choose(
    ev,
    y,
    weak=0.19,
    coherent=0.15,
    cluster=0.45,
    quiet=0.003,
    sparse=0.12,
    stable=0.045,
    cut=0.65,
    add=False,
):
    ret = scores(ev, y)
    if ret is None:
        return
    w, sig, mob, z, mag, coh, q1, md, q3, bridge = ret
    # Very weak rows and directionally coherent common movement have low
    # likelihood under an independent broad row-noise model.
    veto = (mag < weak) | ((mag < cluster) & (coh < coherent))
    veto |= (mag < cluster) & (q1 < 0.035) & (np.mean(np.minimum(abs(z), 1), 1) < 0.40)
    calm = mob < quiet
    if calm.sum() >= 3 and np.quantile(mob, 0.75) > 0.01:
        core = np.mean(abs(z[:, calm]) < stable, axis=1)
        veto |= (md < sparse) | ((q1 < sparse) & (core >= cut))
        if add:
            enough = np.mean(abs(z[:, calm]) > 0.14, 1) >= 0.6
            var = (q1 > 0.055) & (q3 > 0.62) & (coh > 0.54)
            # Abrupt in several stable coordinates, with independent deviations
            # in the remainder. Require local VAE surprise as a second view.
            surprises = abs(ev.x - ev.gl) / sig
            active = np.mean(surprises[:, calm] > 0.08, 1) >= 0.5
            augment = ~w & enough & var & active
        else:
            augment = np.zeros_like(w)
    else:
        augment = np.zeros_like(w)
    exclude = w & veto
    return w, exclude, augment


def review(ev, y, f, pred="same", **kw):
    result = choose(ev, y, **kw)
    if result is None:
        return 0
    w, exclude, augment = result
    x = ev.x
    m = (w & ~exclude) | augment
    y[exclude] = x[exclude]
    f[exclude] = False
    s = ev.rowstats[2]
    update = augment.copy()
    if pred == "linear":
        update = m
    if pred == "auto" and np.quantile(s, 0.75) > 0.01 and np.median(s) > 0.023:
        update = m
    if update.any():
        fill = linear(np.where(m[:, None], np.nan, x))
        y[update] = fill[update]
        f[update] = True
    return int(exclude.sum()), int(augment.sum()), int(update.sum())


def estimate(ev, y, ref, gain=1.0):
    """Local posterior on the residual row noise, estimated from visible increments."""
    w, sig, mob, z, mag, coh, q1, md, q3, b = ev.rowstats
    x = ev.x
    clean = ~ref
    pair = clean[1:] & clean[:-1]
    delta = np.diff(x, axis=0)[pair] / sig
    # A clipped lag covariance retains infrequent correlated state transitions.
    d = delta.clip(-1.4, 1.4)
    cov = 0.45 * d.T @ d / max(1, len(d))
    post = cov @ np.linalg.inv(cov + np.eye(len(sig)) / gain)
    return y[ref] + ((x[ref] - y[ref]) / sig @ post) * sig


def proposal(
    ev,
    y,
    flags,
    add=True,
    local=False,
    spectral=0.0,
    window=256,
    reg=0.1,
    gain=0.0,
    raw=False,
    **kwargs,
):
    result = choose(ev, y, add=add, **kwargs)
    if result is None:
        return 0
    w, exclude, augment = result
    x = ev.x
    sig = ev.rowstats[1]
    mob = ev.rowstats[2]
    # Intermittent step channels require a state-based prior. Their residual
    # distribution is not a calibrated independent row-noise scale.
    if np.mean(mob < 0.002) > 0.30:
        return 0
    active = np.median(mob) > 0.022
    mask = (w & ~exclude) | augment
    reduced = np.where(mask[:, None], np.nan, x)
    u = linear(reduced)
    if spectral and (active or raw):
        if not hasattr(ev, "field_preds"):
            ev.field_preds = {}
        key = (window, reg, mask.tobytes())
        if key not in ev.field_preds:
            scale = ev.s
            zz = (reduced - ev.m) / scale
            val = Field(zz, window, reg).predict(zz)
            ev.field_preds[key] = val[mask] * scale + ev.m
        u[mask] += spectral * (ev.field_preds[key] - u[mask])
    if gain:
        u[mask] = estimate(ev, u, mask, gain)
    f = flags
    changed = mask | w
    y[changed] = u[changed]
    f[changed] = mask[changed, None]
    return int(exclude.sum()), int(augment.sum()), int(mask.sum())
