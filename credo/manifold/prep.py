"""CREDO step 0 (spec 'Step 0: preprocessing'): assertions, R0 base, robust scaling, channel statistics, Spearman matrix of
first differences, RPCA reference (frozen RPCA configuration of the dataset, passed in params['rpca']; WADI: RPCA defaults)."""

import os
import sys
import time

import numpy as np

from . import (
    rpca_ref as LW,
)  # verbatim copies of the benchmark's R0 and RPCA building blocks (sandbox mounts only own code)
from .common import Ctx

bench_r0 = LW.r0

RPCA_DEFAULTS = dict(lam_mult=1.0, window=24, k=3.0, block=8192)


def robust_params(X, obs, floor=False):

    C = X.shape[1]
    med = np.zeros(C)
    q = np.ones(C)
    for c in range(C):
        v = X[obs[:, c], c]
        if v.size == 0:
            continue
        med[c] = np.median(v)
        iqr = np.subtract(*np.percentile(v, [75, 25]))
        if floor:
            p99, p1 = np.percentile(v, [99, 1])
            qq = max(float(iqr), 0.05 * float(p99 - p1))
            if qq <= 0:
                qq = float(np.std(v))
            q[c] = qq if qq > 0 else 1.0
            continue
        if iqr <= 0:
            iqr = 1.4826 * np.median(np.abs(v - med[c]))
        q[c] = iqr if iqr > 0 else 1.0
    return med, q


def channel_stats(X0s, obs, max_lag=2048):
    T, C = X0s.shape
    st = {
        k: np.zeros(C)
        for k in (
            "n_unique",
            "unique_cover",
            "frac_nonneg_diff",
            "frac_at_minmax",
            "acf_period",
            "acf_strength",
            "adf_p",
            "diffvar_ratio",
        )
    }
    try:
        from statsmodels.tsa.stattools import adfuller
    except ImportError:
        adfuller = None
    for c in range(C):
        v = X0s[obs[:, c], c]
        if v.size < 4:
            st["adf_p"][c] = 1.0
            continue
        vals, cnt = np.unique(v, return_counts=True)
        st["n_unique"][c] = len(vals)
        st["unique_cover"][c] = np.sort(cnt)[::-1][:10].sum() / v.size
        d = np.diff(v)
        st["frac_nonneg_diff"][c] = float(np.mean(d >= 0)) if d.size else 1.0
        st["frac_at_minmax"][c] = float(np.mean((v == v.min()) | (v == v.max())))
        st["diffvar_ratio"][c] = float(np.var(d) / np.var(v)) if np.var(v) > 0 else 0.0
        x = X0s[:, c] - X0s[:, c].mean()
        n = int(2 ** np.ceil(np.log2(2 * T)))
        f = np.fft.rfft(x, n=n)
        ac = np.fft.irfft(f * np.conj(f), n=n)[:T]
        if ac[0] > 0:
            ac = ac / ac[0]
            hi = min(max_lag, T - 1)
            if hi > 2:
                seg = ac[2 : hi + 1]  # main period = highest local ACF peak in lags 2..2048
                pk = np.where((seg[1:-1] >= seg[:-2]) & (seg[1:-1] >= seg[2:]))[0] + 1
                if pk.size:
                    i = int(pk[np.argmax(seg[pk])])
                    st["acf_period"][c] = 2 + i
                    st["acf_strength"][c] = float(seg[i])
        if adfuller is not None:
            sub = v[:: max(1, v.size // 20000)]
            try:
                st["adf_p"][c] = (
                    float(adfuller(sub, maxlag=24, autolag=None)[1]) if np.ptp(sub) > 0 else 1.0
                )
            except Exception:
                st["adf_p"][c] = 1.0
    return st


def spearman_diff(X0s):
    D = np.diff(X0s, axis=0)
    Rk = np.argsort(np.argsort(D, axis=0, kind="stable"), axis=0, kind="stable").astype(np.float64)
    Rk -= Rk.mean(0)
    sd = Rk.std(0)
    sd[sd == 0] = 1.0
    Rk /= sd
    R = (Rk.T @ Rk) / len(Rk)
    np.fill_diagonal(R, 1.0)
    const = D.std(0) == 0
    R[const, :] = 0
    R[:, const] = 0
    R[const, const] = 1.0
    return np.clip(R, -1, 1)


def rpca_sparse(D_raw, lam_mult=1.0, window=24, k=3.0, block=8192, **_):
    """local_worker.rpca (unchanged algorithm, same building blocks), additionally returning the averaged |S| in RPCA's own
    robust scale: the 5th probe needs |S^rpca| on every cell, which rpca() does not return"""
    D = np.asarray(D_raw, float)
    T, F = D.shape
    med = np.nanmedian(D, 0)
    sc = np.array([LW.robust_scale(D[:, c]) for c in range(F)])
    Z = (D - med) / sc
    w = int(min(window, max(2, T // 4)))
    Sz = np.zeros((T, F))
    cnt = np.zeros((T, 1))
    for a in list(range(0, max(T - w, 0) + 1, block)) or [0]:
        b = min(T, a + block + w)
        Zb = Z[a:b]
        rows = len(Zb) - w + 1
        if rows < 2:
            continue
        idx = np.arange(rows)[:, None] + np.arange(w)[None, :]
        M = Zb[idx].transpose(0, 2, 1).reshape(rows, F * w)
        Om = ~np.isnan(M)
        L, S = LW._rpca(np.nan_to_num(M), Om, lam_mult / np.sqrt(max(M.shape)))
        np.add.at(
            Sz[a:b], idx.reshape(-1), np.abs(S).reshape(rows, F, w).transpose(0, 2, 1).reshape(-1, F)
        )
        np.add.at(cnt[a:b], idx.reshape(-1), 1)
    return Sz / np.maximum(cnt, 1)


def prepare(dirty, ts, run_id, params=None, with_rpca=True):
    t0 = time.time()
    params = dict(params or {})
    X_raw = np.asarray(dirty, np.float64)
    ts = np.asarray(ts)
    assert X_raw.ndim == 2 and len(ts) == X_raw.shape[0], "shape mismatch between dirty.npy and ts.npy"
    assert np.all(np.diff(ts) > 0), "time stamps must be strictly increasing"
    T, C = X_raw.shape
    obs = ~np.isnan(X_raw)
    R0 = bench_r0(X_raw)
    for c in range(C):  # an all-missing channel: R0 cannot fill it
        if not obs[:, c].any():
            R0[:, c] = 0.0
    med, q = robust_params(X_raw, obs, floor=bool(params.get("scale_floor")))
    X = (X_raw - med) / q
    X0 = (R0 - med) / q
    ctx = Ctx(
        run_id=run_id, T=T, C=C, ts=ts, X_raw=X_raw, obs=obs, X=X, X0=X0, med=med, q=q, params=params
    )
    ctx.meta["timing"] = {}
    ctx.stats = channel_stats(X0, obs)
    ctx.R = spearman_diff(X0)
    ctx.meta["timing"]["prep_stats_s"] = round(time.time() - t0, 2)
    if with_rpca:
        t1 = time.time()
        rp = dict(RPCA_DEFAULTS, **(params.get("rpca") or {}))
        ctx.S_rpca = rpca_sparse(X_raw, **rp)
        ctx.meta["rpca_params"] = rp
        ctx.meta["timing"]["rpca_s"] = round(time.time() - t1, 2)
    else:
        ctx.S_rpca = np.zeros((T, C))
    return ctx, R0
