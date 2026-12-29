import numpy as np
from numba import njit, prange

WINDOWS = (16, 64, 256)
SUM_THR = 3.0
LOC_THR = 4.0
LOC_RMS_WIN = 32
BLK_RMS_WIN = 64
RMS_THR = 1.5
LOC_RMS_MIN = 8
BLK_RMS_MIN = 16
PAD = 64
MERGE_GAP = 32


@njit(cache=True)
def _scan_1d(
    zb, okb, zl, okl, rho, stair, windows, sum_thr, loc_thr, lw, bw, rms_thr, lmin, bmin, pad, gap, out
):
    T = zb.shape[0]
    cb = np.zeros(T + 1)
    cbb = np.zeros(T + 1)
    cll = np.zeros(T + 1)
    cr = np.zeros(T + 1)
    nb = np.zeros(T + 1, np.int64)
    nl = np.zeros(T + 1, np.int64)
    for i in range(T):
        cb[i + 1] = cb[i]
        cbb[i + 1] = cbb[i]
        cll[i + 1] = cll[i]
        nb[i + 1] = nb[i]
        nl[i + 1] = nl[i]
        cr[i + 1] = cr[i] + rho[i]
        if okb[i]:
            cb[i + 1] += zb[i]
            cbb[i + 1] += zb[i] * zb[i]
            nb[i + 1] += 1
        if okl[i]:
            cll[i + 1] += zl[i] * zl[i]
            nl[i + 1] += 1
    d = np.zeros(T + 1, np.int64)
    for wi in range(windows.shape[0]):
        w = windows[wi]
        for i in range(T - w + 1):
            n = nb[i + w] - nb[i]
            if n == 0:
                continue
            rb = (cr[i + w] - cr[i]) / w
            if rb > 0.98:
                rb = 0.98
            if rb < 0.0:
                rb = 0.0
            S = cb[i + w] - cb[i]
            if S * S > sum_thr * sum_thr * n * (1.0 + rb) / (1.0 - rb):
                d[i] += 1
                d[i + w] -= 1
    for i in range(T):
        if okl[i] and abs(zl[i]) > loc_thr:
            d[i] += 1
            d[i + 1] -= 1
    lim = rms_thr * rms_thr
    if not stair:
        for i in range(T - lw + 1):
            n = nl[i + lw] - nl[i]
            if n >= lmin and cll[i + lw] - cll[i] > lim * n:
                d[i] += 1
                d[i + lw] -= 1
    for i in range(T - bw + 1):
        n = nb[i + bw] - nb[i]
        if n >= bmin and cbb[i + bw] - cbb[i] > lim * n:
            d[i] += 1
            d[i + bw] -= 1
    # coverage -> padded -> merged
    cov = np.zeros(T, np.bool_)
    acc = 0
    for i in range(T):
        acc += d[i]
        cov[i] = acc > 0
    for i in range(T):
        out[i] = False
    last_e = -1 << 40
    i = 0
    while i < T:
        if cov[i]:
            j = i + 1
            while j < T and cov[j]:
                j += 1
            s = max(0, i - pad)
            e = min(T, j + pad)
            if s - last_e < gap:
                s = max(0, last_e)
            for k in range(s, e):
                out[k] = True
            last_e = e
            i = j
        else:
            i += 1


@njit(cache=True, parallel=True)
def _scan_all(
    ZB, OKB, ZL, OKL, RH, ST, windows, sum_thr, loc_thr, lw, bw, rms_thr, lmin, bmin, pad, gap, OUT
):
    T, C = ZB.shape
    for c in prange(C):
        out = np.empty(T, np.bool_)
        _scan_1d(
            ZB[:, c].copy(),
            OKB[:, c].copy(),
            ZL[:, c].copy(),
            OKL[:, c].copy(),
            RH[:, c].copy(),
            ST[c],
            windows,
            sum_thr,
            loc_thr,
            lw,
            bw,
            rms_thr,
            lmin,
            bmin,
            pad,
            gap,
            out,
        )
        OUT[:, c] = out


def candidate_regions(
    z_blk,
    z_loc,
    rho,
    obs,
    stair=None,
    windows=WINDOWS,
    sum_thr=SUM_THR,
    loc_thr=LOC_THR,
    loc_rms_win=LOC_RMS_WIN,
    blk_rms_win=BLK_RMS_WIN,
    rms_thr=RMS_THR,
    pad=PAD,
    merge_gap=MERGE_GAP,
):

    zb = np.asarray(z_blk, np.float64)
    one = zb.ndim == 1
    if one:
        zb = zb[:, None]
    T, C = zb.shape
    zl = np.asarray(z_loc, np.float64).reshape(T, C)
    rh = np.asarray(rho, np.float64).reshape(T, C)
    ob = np.asarray(obs, bool).reshape(T, C)
    okb = ob & np.isfinite(zb)
    okl = ob & np.isfinite(zl)
    rh = np.clip(np.where(np.isfinite(rh), rh, 0.0), 0.0, 0.98)
    st = np.zeros(C, np.bool_) if stair is None else np.asarray(stair, np.bool_).reshape(C)
    out = np.zeros((T, C), np.bool_)
    _scan_all(
        np.ascontiguousarray(np.where(okb, zb, 0.0)),
        np.ascontiguousarray(okb),
        np.ascontiguousarray(np.where(okl, zl, 0.0)),
        np.ascontiguousarray(okl),
        np.ascontiguousarray(rh),
        st,
        np.asarray(windows, np.int64),
        float(sum_thr),
        float(loc_thr),
        int(loc_rms_win),
        int(blk_rms_win),
        float(rms_thr),
        LOC_RMS_MIN,
        BLK_RMS_MIN,
        int(pad),
        int(merge_gap),
        out,
    )
    return out[:, 0] if one else out


def regions_of(mask):
    """contiguous True runs of a 1-D bool array -> (starts, ends_excl) int64"""
    m = np.asarray(mask, bool)
    d = np.diff(np.concatenate([[0], m.view(np.int8), [0]]))
    return np.flatnonzero(d == 1).astype(np.int64), np.flatnonzero(d == -1).astype(np.int64)
