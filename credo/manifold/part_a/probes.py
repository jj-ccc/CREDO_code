"""CREDO A1: five probes and their robust z-scores (spec 'A1 探针').

Raw scores per cell (t, c), all in scaled units:
  0 spike : |x_{t+1} - 2 x_t + x_{t-1}| on X0 (R0-filled; edge-replicated, so s_0 = |x_1 - x_0|)
  1 stuck : log(1 + number of zero first differences in the run of equal consecutive *observed* values containing the cell)
            (missing cells are skipped, so a stuck value spanning a gap stays one run); CONT channels only, else 0
  2 noise : (x - median9(x))^2 on X0 (centered 9-point rolling median, edge-replicated); residual set to 0 on missing
            cells; summed over a centered length-32 window [t-16, t+16) (edge windows rescaled to 32 cells)
  3 cross : |y - yhat| of a Huber ridge regression of the channel on its top-3 partners (ctx.partners) at lags -2..2
            (X0 values, edge-replicated) + intercept; ridge 1e-2 on the sum-of-weights-normalised Gram matrix (intercept not
            penalised), Huber threshold 1.345 * (1.4826 MAD of residuals), 1 OLS + 4 IRLS iterations, fitted on observed cells
            (deterministic stride subsample of <= 262144 rows for speed), residual on every observed cell; isolated -> 0
  4 rpca  : |S_rpca| (ctx.S_rpca; zeros if absent)
Robust z per channel and probe over observed cells: z = (s - median) / (1.4826 MAD); if MAD = 0 the scale is
1.4826 * mean|s - median|, and 1 if that is also 0.
Missing cells: Z = NaN, u = +inf (never used: pi = 0 there). u = max_k z_k on observed cells.
"""

import numpy as np
import numba as nb

from ..common import CONT

PROBE_NAMES = ("spike", "stuck", "noise", "cross", "rpca")
MED_WIN = 9
NOISE_WIN = 32
LAGS = (-2, -1, 0, 1, 2)
RIDGE = 1e-2
HUBER_K = 1.345
IRLS_ITERS = 4
FIT_MAX_ROWS = 262144


# ----------------------------------------------------------------------------------------------------------- kernels
@nb.njit(parallel=True, cache=True)
def _median9_cols(X):
    """centered 9-point rolling median per column, edge-replicated"""
    T, C = X.shape
    out = np.empty_like(X)
    h = MED_WIN // 2
    for c in nb.prange(C):
        buf = np.empty(MED_WIN)
        for t in range(T):
            for k in range(MED_WIN):
                j = t - h + k
                if j < 0:
                    j = 0
                elif j > T - 1:
                    j = T - 1
                buf[k] = X[j, c]
            # insertion sort of 9 values
            for i in range(1, MED_WIN):
                v = buf[i]
                j = i - 1
                while j >= 0 and buf[j] > v:
                    buf[j + 1] = buf[j]
                    j -= 1
                buf[j + 1] = v
            out[t, c] = buf[h]
    return out


@nb.njit(cache=True)
def _zero_diff_runs(v):
    """for each element: number of zero first differences in its run of equal consecutive values (run length - 1)"""
    n = v.shape[0]
    out = np.zeros(n)
    i = 0
    while i < n:
        j = i + 1
        while j < n and v[j] == v[i]:
            j += 1
        L = j - i - 1
        for k in range(i, j):
            out[k] = L
        i = j
    return out


# ------------------------------------------------------------------------------------------------------------ helpers
def robust_z(S, obs):
    """per-column robust z over observed cells: (s - median) / (1.4826 MAD); MAD = 0 -> 1.4826 mean|s - med|, else 1.
    Returns float64 (T, C) with NaN on missing cells."""
    T, C = S.shape
    Z = np.full((T, C), np.nan)
    for c in range(C):
        m = obs[:, c]
        v = S[m, c]
        if v.size == 0:
            continue
        med = np.median(v)
        dev = np.abs(v - med)
        sc = 1.4826 * np.median(dev)
        if not sc > 0:
            sc = 1.4826 * dev.mean()
        if not sc > 0:
            sc = 1.0
        Z[m, c] = (v - med) / sc
    return Z


def _spike(X0):
    P = np.pad(X0, ((1, 1), (0, 0)), mode="edge")
    return np.abs(P[2:] - 2.0 * P[1:-1] + P[:-2])


def _stuck(X, obs, ctype):
    T, C = X.shape
    S = np.zeros((T, C))
    for c in range(C):
        if ctype[c] != CONT:
            continue
        m = obs[:, c]
        if m.sum() < 2:
            continue
        S[m, c] = np.log1p(_zero_diff_runs(np.ascontiguousarray(X[m, c])))
    return S


def _noise(X0, obs):
    T, C = X0.shape
    med = _median9_cols(np.ascontiguousarray(X0))
    r2 = np.where(obs, (X0 - med) ** 2, 0.0)
    del med
    cs = np.zeros((T + 1, C))
    np.cumsum(r2, axis=0, out=cs[1:])
    h = NOISE_WIN // 2
    t = np.arange(T)
    lo = np.clip(t - h, 0, T)
    hi = np.clip(t + h, 0, T)
    out = cs[hi] - cs[lo]
    out *= (NOISE_WIN / (hi - lo).astype(np.float64))[:, None]
    return out


def _lagged(X0, chans):
    """design matrix (T, len(chans) * 5 + 1): partner values at lags -2..2 (x_{t+l}, edge-replicated) + intercept"""
    T = X0.shape[0]
    P = np.pad(X0[:, chans], ((2, 2), (0, 0)), mode="edge")
    cols = [P[2 + l : 2 + l + T] for l in LAGS]
    A = np.empty((T, len(chans) * len(LAGS) + 1))
    k = 0
    for j in range(len(chans)):
        for col in cols:
            A[:, k] = col[:, j]
            k += 1
    A[:, -1] = 1.0
    return A


def huber_ridge(A, y, ridge=RIDGE, k=HUBER_K, iters=IRLS_ITERS):
    """Huber-weighted ridge by IRLS; last column of A is the (unpenalised) intercept. Returns beta."""
    p = A.shape[1]
    pen = np.full(p, ridge)
    pen[-1] = 0.0
    w = np.ones(len(y))
    beta = np.zeros(p)
    for it in range(iters + 1):
        Aw = A * w[:, None]
        sw = w.sum()
        G = (Aw.T @ A) / sw + np.diag(pen)
        b = (Aw.T @ y) / sw
        try:
            beta = np.linalg.solve(G, b)
        except np.linalg.LinAlgError:
            beta = np.linalg.lstsq(G, b, rcond=None)[0]
        if it == iters:
            break
        r = y - A @ beta
        s = 1.4826 * np.median(np.abs(r - np.median(r)))
        if not s > 0:
            break
        ar = np.abs(r)
        w = np.minimum(1.0, k * s / np.maximum(ar, 1e-300))
    return beta


def _cross(X0, obs, partners, isolated):
    T, C = X0.shape
    S = np.zeros((T, C))
    for c in range(C):
        if isolated[c]:
            continue
        chans = [int(p) for p in partners[c] if p >= 0]
        if not chans:
            continue
        m = obs[:, c]
        n = int(m.sum())
        if n < 4 * (len(chans) * len(LAGS) + 1):
            continue
        A = _lagged(X0, chans)
        y = X0[:, c]
        rows = np.flatnonzero(m)
        if n > FIT_MAX_ROWS:
            rows = rows[np.linspace(0, n - 1, FIT_MAX_ROWS).astype(np.int64)]
        beta = huber_ridge(A[rows], y[rows])
        S[m, c] = np.abs(y[m] - A[m] @ beta)
        del A
    return S


# --------------------------------------------------------------------------------------------------------------- main
def raw_probes(ctx, ctype=None, partners=None, isolated=None):
    """generator of (k, raw score (T, C) float64) for the 5 probes"""
    if ctype is None or partners is None or isolated is None:
        from .channels import channel_types, grouping

        if ctype is None:
            ctype = ctx.ctype if ctx.ctype is not None else channel_types(ctx)[0]
        if partners is None or isolated is None:
            if ctx.partners is not None and ctx.isolated is not None:
                partners, isolated = ctx.partners, ctx.isolated
            else:
                _, _, isolated, partners = grouping(ctx)
    X0 = np.asarray(ctx.X0, np.float64)
    obs = ctx.obs
    yield 0, _spike(X0)
    yield 1, _stuck(ctx.X, obs, ctype)
    yield 2, _noise(X0, obs)
    yield 3, _cross(X0, obs, partners, isolated)
    S = ctx.S_rpca if ctx.S_rpca is not None else np.zeros_like(X0)
    yield 4, np.abs(np.asarray(S, np.float64))


def probes(ctx):
    """-> (Z (5, T, C) float32 robust z-scores, NaN on missing cells; u (T, C) float64 = max_k Z, +inf on missing cells)"""
    T, C = ctx.T, ctx.C
    Z = np.empty((5, T, C), np.float32)
    u = np.full((T, C), -np.inf)
    for k, S in raw_probes(ctx, ctx.ctype, ctx.partners, ctx.isolated):
        z = robust_z(S, ctx.obs)
        del S
        Z[k] = z
        np.fmax(u, z, out=u)
        del z
    u[~ctx.obs] = np.inf
    return Z, u
