"""Conditional temporal interpolation with empirical lag covariance and optional peer innovations."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.fft import rfft, irfft, next_fast_len
from credo.proposals.repair import runs


def covariance(v, cap=512, clip=8.0):
    obs = np.isfinite(v)
    w = np.where(obs, np.clip(v, -clip, clip), 0.0)
    w -= obs * (w.sum() / max(1, obs.sum()))
    n = next_fast_len(len(w) + cap)

    def acf(a):
        f = rfft(a, n)
        return irfft(f * f.conj(), n)[: cap + 1]

    cov = acf(w) / np.maximum(1, acf(obs.astype(float)))
    # Bartlett taper and a small innovation-dependent nugget.
    cov *= np.maximum(0, 1 - (np.arange(len(cov)) / cap)) ** 2
    cov[0] += max(1.0e-7, (cov[0] - cov[1]) * 0.02)
    return cov


def bridge(v, hole, cov):
    # Fit weights once per gap length. Replace a missing support value with the nearest visible one.
    left, right = (
        np.flatnonzero(np.diff(np.r_[False, hole, False].astype(int)) == 1),
        np.flatnonzero(np.diff(np.r_[False, hole, False].astype(int)) == -1),
    )
    if not len(left) or hole.all():
        return v.copy()
    out = v.copy()
    visible = np.flatnonzero(~hole)
    lengths = right - left
    vfill = np.interp(np.arange(len(v)), visible, v[visible])
    off = np.array([0, 1, 2, 3, 5, 7, 10, 15, 22, 32, 45, 65, 90, 125])
    for L in np.unique(lengths):
        a = left[lengths == L]
        b = a + L
        if L > 220:
            ii = a[:, None] + np.arange(L)
            out[ii] = vfill[ii]
            continue
        anchors = np.r_[-off - 1, L + off]
        K = cov[abs(anchors[:, None] - anchors[None, :])]
        D = cov[abs(anchors[:, None] - np.arange(L))]
        eps = max(1e-7, 0.02 * (cov[0] - cov[1]), -np.linalg.eigvalsh(K)[0] + 0.004 * cov[0])
        W = np.linalg.solve(K + eps * np.eye(len(K)), D).T
        W += (1 - W.sum(1, keepdims=True)) / len(anchors)
        if np.max(abs(W).sum(1)) > 4.0:
            ii = a[:, None] + np.arange(L)
            out[ii] = vfill[ii]
            continue
        pos = a[:, None] + anchors[None, :]
        estimates = vfill[np.clip(pos, 0, len(v) - 1)] @ W.T
        out[a[:, None] + np.arange(L)] = estimates
    return out


def conditioned(z, steps=25, clip=8.0, reg=0.03):
    obs = np.isfinite(z)
    capped = np.where(obs, np.clip(z, -clip, clip), 0.0)

    def sm(a):
        return uniform_filter1d(a, steps, axis=0, mode="nearest")

    hp = np.where(obs, capped - sm(capped) / np.maximum(0.1, sm(obs.astype(float))), 0.0)
    # Estimate relationships from simultaneous fluctuations at this time scale.
    G = (hp.T @ hp) / len(hp)
    I = np.linalg.inv(G + np.diag(np.maximum(1.0e-5, reg * np.diag(G))))
    coef = -I / np.diag(I)
    np.fill_diagonal(coef, 0)
    return hp @ coef


def impute(z, steps=0, clip=8.0, reg=0.03):
    proxy = conditioned(z, steps, clip, reg) if steps else np.zeros_like(z)
    res = z - proxy
    out = z.copy()
    for c in range(z.shape[1]):
        hide = ~np.isfinite(z[:, c])
        if not hide.any() or hide.all():
            continue
        cov = covariance(res[:, c], clip=clip)
        out[:, c] = bridge(res[:, c], hide, cov) + proxy[:, c]
    return out
