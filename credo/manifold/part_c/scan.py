"""CREDO C4: candidate regions by multi-scale scanning (spec 'C4 候选区：多尺度扫描'), plus the AR(1) whitening used by
C3-C5.

Whitening: u_t = r_t - phi r_{t-1} when r_{t-1} is observed and in the same block, else u_t = sqrt(1 - phi^2) r_t
(Prais-Winsten first-observation rule, so u has variance sigma_w^2 everywhere under AR(1)). A "block" is a contiguous run
of cells that is treated as its own series (a fold block for segment_fold, a validation-anchor run for calibration);
cells with block id < 0 are excluded. Missing cells contribute 0 to every sum.

Scan rule per channel (vectorised by prefix sums, O(T) per window size):
  * windows w in {1, 16, 64, 256}: |sum_window u| / (sigma_w sqrt(n_obs)) > 3  -> whole window is candidate
  * windows of 32: sqrt(mean r^2) > 1.5 sigma_c (only windows with >= 8 observed cells)  -> candidate (noise segments)
  * each covered run is padded by 64 on both sides (clipped to its block); regions closer than 32 are merged.
Everything outside the returned regions is judged clean.
"""

import math

import numpy as np
from numba import njit

WINDOWS = (1, 16, 64, 256)
THR = 3.0
RMS_WIN = 32
RMS_THR = 1.5
RMS_MIN_OBS = 8
PAD = 64
MERGE_GAP = 32
SIGMA_FLOOR = (
    1e-3  # scaled units; a channel with MAD 0 would otherwise give infinite evidence everywhere
)


@njit(cache=True)
def _whiten_1d(r, ok, blk, phi):
    n = r.shape[0]
    u = np.full(n, np.nan)
    pw = math.sqrt(max(1.0 - phi * phi, 0.0))
    for t in range(n):
        if ok[t] and blk[t] >= 0:
            if t > 0 and ok[t - 1] and blk[t - 1] == blk[t]:
                u[t] = r[t] - phi * r[t - 1]
            else:
                u[t] = pw * r[t]
    return u


def whiten(r, phi, obs=None, blk=None):
    """AR(1) whitening. r: (T,) or (T,C) scaled residual (NaN or anything at missing cells); phi: scalar or (C,);
    obs: bool mask like r (default: finite r); blk: (T,) int block ids (default: one block). Returns u with NaN at
    missing / excluded cells."""
    r = np.asarray(r, np.float64)
    one = r.ndim == 1
    R = r[:, None] if one else r
    T, C = R.shape
    ok = np.isfinite(R) if obs is None else (np.asarray(obs, bool).reshape(T, C) & np.isfinite(R))
    blk = np.zeros(T, np.int64) if blk is None else np.asarray(blk, np.int64)
    ph = np.broadcast_to(np.asarray(phi, np.float64), (C,))
    U = np.empty((T, C))
    for c in range(C):
        U[:, c] = _whiten_1d(
            np.ascontiguousarray(np.where(ok[:, c], R[:, c], 0.0)),
            np.ascontiguousarray(ok[:, c]),
            blk,
            float(ph[c]),
        )
    return U[:, 0] if one else U


@njit(cache=True)
def _scan_core(u, r, ok, blk, sw, sg, windows, thr, rms_win, rms_thr, rms_min, pad, gap):
    """returns (starts, ends_excl, block_start) of candidate regions on one channel"""
    n = u.shape[0]
    cu = np.zeros(n + 1)
    cr = np.zeros(n + 1)
    cn = np.zeros(n + 1, np.int64)
    for i in range(n):
        good = ok[i] and blk[i] >= 0 and np.isfinite(u[i]) and np.isfinite(r[i])
        if good:
            cu[i + 1] = cu[i] + u[i]
            cr[i + 1] = cr[i] + r[i] * r[i]
            cn[i + 1] = cn[i] + 1
        else:
            cu[i + 1] = cu[i]
            cr[i + 1] = cr[i]
            cn[i + 1] = cn[i]
    d = np.zeros(n + 1, np.int64)
    for wi in range(windows.shape[0]):
        w = windows[wi]
        if w > n:
            continue
        lim = thr * sw
        for i in range(n - w + 1):
            b0 = blk[i]
            if b0 < 0 or blk[i + w - 1] != b0:
                continue
            nn = cn[i + w] - cn[i]
            if nn == 0:
                continue
            if abs(cu[i + w] - cu[i]) > lim * math.sqrt(nn):
                d[i] += 1
                d[i + w] -= 1
    w = rms_win
    lim2 = (rms_thr * sg) ** 2
    if w <= n:
        for i in range(n - w + 1):
            b0 = blk[i]
            if b0 < 0 or blk[i + w - 1] != b0:
                continue
            nn = cn[i + w] - cn[i]
            if nn < rms_min:
                continue
            if cr[i + w] - cr[i] > lim2 * nn:
                d[i] += 1
                d[i + w] -= 1
    cov = np.zeros(n, np.bool_)
    acc = 0
    for i in range(n):
        acc += d[i]
        cov[i] = acc > 0
    bst = np.empty(n, np.int64)
    ben = np.empty(n, np.int64)
    for i in range(n):
        bst[i] = bst[i - 1] if (i > 0 and blk[i - 1] == blk[i]) else i
    for i in range(n - 1, -1, -1):
        ben[i] = ben[i + 1] if (i < n - 1 and blk[i + 1] == blk[i]) else i + 1
    rs = np.empty(n, np.int64)
    re = np.empty(n, np.int64)
    rb = np.empty(n, np.int64)
    nr = 0
    i = 0
    while i < n:
        if cov[i] and blk[i] >= 0:
            j = i + 1
            while j < n and cov[j] and blk[j] == blk[i]:
                j += 1
            s = max(i - pad, bst[i])
            e = min(j + pad, ben[i])
            if nr > 0 and rb[nr - 1] == bst[i] and s - re[nr - 1] < gap:
                if e > re[nr - 1]:
                    re[nr - 1] = e
            else:
                rs[nr] = s
                re[nr] = e
                rb[nr] = bst[i]
                nr += 1
            i = j
        else:
            i += 1
    return rs[:nr].copy(), re[:nr].copy(), rb[:nr].copy()


def scan_1d(
    u,
    r,
    ok,
    blk,
    sigma_w,
    sigma,
    windows=WINDOWS,
    thr=THR,
    rms_win=RMS_WIN,
    rms_thr=RMS_THR,
    rms_min_obs=RMS_MIN_OBS,
    pad=PAD,
    merge_gap=MERGE_GAP,
):
    """one channel; returns int64 arrays (starts, ends_excl, block_start)"""
    u = np.ascontiguousarray(u, np.float64)
    r = np.ascontiguousarray(np.where(np.isfinite(r), r, 0.0), np.float64)
    ok = np.ascontiguousarray(ok, np.bool_)
    blk = np.zeros(len(u), np.int64) if blk is None else np.ascontiguousarray(blk, np.int64)
    sw = max(float(sigma_w), SIGMA_FLOOR) if np.isfinite(sigma_w) else SIGMA_FLOOR
    sg = max(float(sigma), SIGMA_FLOOR) if np.isfinite(sigma) else SIGMA_FLOOR
    return _scan_core(
        u,
        r,
        ok,
        blk,
        sw,
        sg,
        np.asarray(windows, np.int64),
        float(thr),
        int(rms_win),
        float(rms_thr),
        int(rms_min_obs),
        int(pad),
        int(merge_gap),
    )


def candidate_regions(uw, r, sigma_w, sigma, obs, blk=None, **kw):
    """C4. uw, r: (T,C) whitened / raw residual in scaled units (any value at missing cells); sigma_w, sigma: (C,);
    obs: (T,C) bool; blk: optional (T,) int block ids (-1 = excluded). Returns a list (one per channel) of [(s, e_excl)].
    """
    uw = np.asarray(uw, np.float64)
    r = np.asarray(r, np.float64)
    if uw.ndim == 1:
        uw, r, obs = uw[:, None], r[:, None], np.asarray(obs).reshape(-1, 1)
    T, C = uw.shape
    sw = np.broadcast_to(np.asarray(sigma_w, np.float64), (C,))
    sg = np.broadcast_to(np.asarray(sigma, np.float64), (C,))
    out = []
    for c in range(C):
        rs, re, _ = scan_1d(
            uw[:, c], r[:, c], obs[:, c] & np.isfinite(uw[:, c]), blk, sw[c], sg[c], **kw
        )
        out.append([(int(a), int(b)) for a, b in zip(rs, re)])
    return out
