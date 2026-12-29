import math

import numpy as np
from numba import njit, prange

GAP = 8  # flank starts 9 cells away from t
TRIM = 0.05
TRIM_C = 1.148
MIN_CELLS = 64
FLOOR_FRAC = 0.05
ABS_FLOOR = 1e-6
RHO_MAX = 0.98
W_LOC = 256
W_BLK = 512
_BIG = np.iinfo(np.int64).max


# ------------------------------------------------------------------------------------------------------ numba core
@njit(cache=True, fastmath={"reassoc", "nsz"})
def _msum(r2, key, lo, hi, R):
    """sum of r2[i] over i in [lo, hi) with key[i] <= R (fixed loop; vectorised reduction, data-independent order)"""
    acc = 0.0
    for i in range(lo, hi):
        acc += r2[i] if key[i] <= R else 0.0
    return acc


@njit(cache=True)
def _fen_add(tree, i, d):
    N = tree.shape[0] - 1
    i += 1
    while i <= N:
        tree[i] += d
        i += i & (-i)


@njit(cache=True)
def _fen_kth(tree, k, top):
    """0-indexed rank of the k-th smallest (k >= 1) element present"""
    N = tree.shape[0] - 1
    pos = 0
    step = top
    while step > 0:
        nx = pos + step
        if nx <= N and tree[nx] < k:
            pos = nx
            k -= tree[nx]
        step >>= 1
    return pos


@njit(cache=True)
def _trimmed_rms_sorted_sq(sq_sorted):
    n = sq_sorted.shape[0]
    if n == 0:
        return np.nan
    k = int(TRIM * n)
    m = n - k
    acc = 0.0
    for j in range(m):
        acc += sq_sorted[j]
    return math.sqrt(acc / m) * TRIM_C


@njit(cache=True)
def _scale_1d(r, ok, W, chan_fallback, out):
    """one channel. r: (T,) float, ok: (T,) bool counted cells. chan_fallback: used when no cell is counted."""
    T = r.shape[0]
    n_ok = 0
    for t in range(T):
        if ok[t]:
            n_ok += 1
    if n_ok == 0:
        v = max(chan_fallback, ABS_FLOOR) if np.isfinite(chan_fallback) else 1.0
        for t in range(T):
            out[t] = v
        return v
    idx = np.empty(n_ok, np.int64)
    a = np.empty(n_ok)
    j = 0
    for t in range(T):
        if ok[t]:
            idx[j] = t
            a[j] = abs(r[t])
            j += 1
    order = np.argsort(a, kind="mergesort")
    key = np.full(T, _BIG, np.int64)
    r2 = np.zeros(T)
    sq = np.empty(n_ok)
    for j in range(n_ok):
        t = idx[order[j]]
        key[t] = j
        sq[j] = a[order[j]] * a[order[j]]
    for t in range(T):
        if ok[t]:
            r2[t] = r[t] * r[t]
    chan = _trimmed_rms_sorted_sq(sq)
    floor = max(FLOOR_FRAC * chan, ABS_FLOOR)
    tree = np.zeros(n_ok + 1, np.int32)
    top = 1
    while top * 2 <= n_ok:
        top *= 2
    cnt = 0
    for i in range(GAP + 1, min(W + GAP, T - 1) + 1):  # right flank of t = 0
        if key[i] != _BIG:
            _fen_add(tree, key[i], 1)
            cnt += 1
    for t in range(T):
        if t > 0:
            i = t - W - GAP - 1  # leaves the left flank
            if i >= 0 and key[i] != _BIG:
                _fen_add(tree, key[i], -1)
                cnt -= 1
            i = t - GAP - 1  # enters the left flank
            if i >= 0 and key[i] != _BIG:
                _fen_add(tree, key[i], 1)
                cnt += 1
            i = t + GAP  # leaves the right flank
            if i < T and key[i] != _BIG:
                _fen_add(tree, key[i], -1)
                cnt -= 1
            i = t + W + GAP  # enters the right flank
            if i < T and key[i] != _BIG:
                _fen_add(tree, key[i], 1)
                cnt += 1
        if cnt < MIN_CELLS:
            s = chan
        else:
            k = int(TRIM * cnt)
            m = cnt - k
            R = _fen_kth(tree, m, top)
            lo1 = max(0, t - W - GAP)
            hi1 = max(0, t - GAP)
            lo2 = min(T, t + GAP + 1)
            hi2 = min(T, t + W + GAP + 1)
            acc = _msum(r2, key, lo1, hi1, R) + _msum(r2, key, lo2, hi2, R)
            s = math.sqrt(acc / m) * TRIM_C
        out[t] = s if s > floor else floor
    return chan


@njit(cache=True, parallel=True)
def _scale_all(R, OK, W, FB, S, CH):
    T, C = R.shape
    for c in prange(C):
        r = R[:, c].copy()
        ok = OK[:, c].copy()
        out = np.empty(T)
        CH[c] = _scale_1d(r, ok, W, FB[c], out)
        S[:, c] = out


@njit(cache=True, fastmath={"reassoc", "nsz"})
def _wsum(v, lo, hi):
    acc = 0.0
    for i in range(lo, hi):
        acc += v[i]
    return acc


@njit(cache=True)
def _rho_1d(z, ok, W, out):
    """direct flank sums (fixed index order, flank cells only): exact w.r.t. cell t and immune to the cancellation a
    huge outlier would cause in prefix sums"""
    T = z.shape[0]
    pp = np.zeros(T)  # pair start i: z_i z_{i+1}            (pair counted: ok[i] and ok[i+1])
    qq = np.zeros(T)  # pair start i: (z_i^2 + z_{i+1}^2) / 2
    N = np.zeros(T + 1, np.int64)  # prefix count of counted cells (integer, exact)
    num_c = 0.0
    den_c = 0.0
    for i in range(T):
        N[i + 1] = N[i] + (1 if ok[i] else 0)
        if i + 1 < T and ok[i] and ok[i + 1]:
            pp[i] = z[i] * z[i + 1]
            qq[i] = 0.5 * (z[i] * z[i] + z[i + 1] * z[i + 1])
            num_c += pp[i]
            den_c += qq[i]
    chan = num_c / den_c if den_c > 0 else 0.0
    chan = min(max(chan, 0.0), RHO_MAX)
    for t in range(T):
        # cells: left [l0, l1), right [r0, r1); pair starts: left [l0, l1 - 1), right [r0, r1 - 1)
        l0 = max(0, t - W - GAP)
        l1 = max(0, t - GAP)
        r0 = min(T, t + GAP + 1)
        r1 = min(T, t + W + GAP + 1)
        nc = (N[l1] - N[l0]) + (N[r1] - N[r0])
        if nc < MIN_CELLS:
            out[t] = chan
            continue
        num = 0.0
        den = 0.0
        if l1 - 1 > l0:
            num += _wsum(pp, l0, l1 - 1)
            den += _wsum(qq, l0, l1 - 1)
        if r1 - 1 > r0:
            num += _wsum(pp, r0, r1 - 1)
            den += _wsum(qq, r0, r1 - 1)
        v = num / den if den > 0 else chan
        out[t] = min(max(v, 0.0), RHO_MAX)


@njit(cache=True, parallel=True)
def _rho_all(Z, OK, W, RH):
    T, C = Z.shape
    for c in prange(C):
        z = Z[:, c].copy()
        ok = OK[:, c].copy()
        out = np.empty(T)
        _rho_1d(z, ok, W, out)
        RH[:, c] = out


MAD_C = 1.4826


@njit(cache=True)
def _fen_sum(tree, i):
    """number of present elements with 0-indexed rank <= i (i < 0 -> 0)"""
    N = tree.shape[0] - 1
    if i >= N:
        i = N - 1
    s = 0
    i += 1
    while i > 0:
        s += tree[i]
        i -= i & (-i)
    return s


@njit(cache=True)
def _kth_dist(tree, top, vs, m, p, n, k):
    """k-th smallest (k >= 1) of |v - m| over the present elements, p = number of present elements <= m: union of the
    ascending lists L_i = m - v_(p - i + 1) (i = 1..p) and R_j = v_(p + j) - m (v_(k) = k-th smallest present value,
    n present elements)"""
    lo = k - (n - p)
    if lo < 0:
        lo = 0
    hi = k if k < p else p
    while lo < hi:
        i = (lo + hi) // 2
        j = k - i
        li1 = m - vs[_fen_kth(tree, p - i, top)]  # L_(i+1)
        rj = vs[_fen_kth(tree, p + j, top)] - m  # R_j
        if li1 < rj:
            lo = i + 1
        else:
            hi = i
    i = lo
    j = k - i
    d = -1.0
    if i > 0:
        d = m - vs[_fen_kth(tree, p - i + 1, top)]
    if j > 0:
        rj = vs[_fen_kth(tree, p + j, top)] - m
        if rj > d:
            d = rj
    return d


@njit(cache=True)
def _flank_mad(tree, top, vs, n):
    """MAD = median |v - median v| of the n present elements (np.median conventions for even n)"""
    if n % 2 == 1:
        m = vs[_fen_kth(tree, (n + 1) // 2, top)]
    else:
        m = 0.5 * (vs[_fen_kth(tree, n // 2, top)] + vs[_fen_kth(tree, n // 2 + 1, top)])
    q = np.searchsorted(vs, m, side="right")
    p = _fen_sum(tree, q - 1)
    if n % 2 == 1:
        return _kth_dist(tree, top, vs, m, p, n, (n + 1) // 2)
    return 0.5 * (
        _kth_dist(tree, top, vs, m, p, n, n // 2) + _kth_dist(tree, top, vs, m, p, n, n // 2 + 1)
    )


@njit(cache=True)
def _scale_1d_t1(ra, ok, oka, W, chan_fallback, out):

    T = ra.shape[0]
    n_ok = 0
    n_all = 0
    for t in range(T):
        if ok[t]:
            n_ok += 1
        if oka[t]:
            n_all += 1
    if n_all == 0:
        v = max(chan_fallback, ABS_FLOOR) if np.isfinite(chan_fallback) else 1.0
        for t in range(T):
            out[t] = v
        return v, 0
    key = np.full(T, _BIG, np.int64)
    r2 = np.zeros(T)
    if n_ok > 0:
        idx = np.empty(n_ok, np.int64)
        a = np.empty(n_ok)
        j = 0
        for t in range(T):
            if ok[t]:
                idx[j] = t
                a[j] = abs(ra[t])
                j += 1
        order = np.argsort(a, kind="mergesort")
        sq = np.empty(n_ok)
        for j in range(n_ok):
            t = idx[order[j]]
            key[t] = j
            sq[j] = a[order[j]] * a[order[j]]
        for t in range(T):
            if ok[t]:
                r2[t] = ra[t] * ra[t]
        chan = _trimmed_rms_sorted_sq(sq)
    else:
        chan = max(chan_fallback, ABS_FLOOR) if np.isfinite(chan_fallback) else 1.0
    floor = max(FLOOR_FRAC * chan, ABS_FLOOR)
    idx2 = np.empty(n_all, np.int64)
    v2 = np.empty(n_all)
    j = 0
    for t in range(T):
        if oka[t]:
            idx2[j] = t
            v2[j] = ra[t]
            j += 1
    order2 = np.argsort(v2, kind="mergesort")
    key2 = np.full(T, _BIG, np.int64)
    vs = np.empty(n_all)
    for j in range(n_all):
        key2[idx2[order2[j]]] = j
        vs[j] = v2[order2[j]]
    tree = np.zeros(n_ok + 1, np.int32)
    tree2 = np.zeros(n_all + 1, np.int32)
    top = 1
    while top * 2 <= n_ok:
        top *= 2
    top2 = 1
    while top2 * 2 <= n_all:
        top2 *= 2
    cnt = 0
    cnt2 = 0
    for i in range(GAP + 1, min(W + GAP, T - 1) + 1):  # right flank of t = 0
        if key[i] != _BIG:
            _fen_add(tree, key[i], 1)
            cnt += 1
        if key2[i] != _BIG:
            _fen_add(tree2, key2[i], 1)
            cnt2 += 1
    n_mad = 0
    for t in range(T):
        if t > 0:
            i = t - W - GAP - 1  # leaves the left flank
            if i >= 0:
                if key[i] != _BIG:
                    _fen_add(tree, key[i], -1)
                    cnt -= 1
                if key2[i] != _BIG:
                    _fen_add(tree2, key2[i], -1)
                    cnt2 -= 1
            i = t - GAP - 1  # enters the left flank
            if i >= 0:
                if key[i] != _BIG:
                    _fen_add(tree, key[i], 1)
                    cnt += 1
                if key2[i] != _BIG:
                    _fen_add(tree2, key2[i], 1)
                    cnt2 += 1
            i = t + GAP  # leaves the right flank
            if i < T:
                if key[i] != _BIG:
                    _fen_add(tree, key[i], -1)
                    cnt -= 1
                if key2[i] != _BIG:
                    _fen_add(tree2, key2[i], -1)
                    cnt2 -= 1
            i = t + W + GAP  # enters the right flank
            if i < T:
                if key[i] != _BIG:
                    _fen_add(tree, key[i], 1)
                    cnt += 1
                if key2[i] != _BIG:
                    _fen_add(tree2, key2[i], 1)
                    cnt2 += 1
        if cnt >= MIN_CELLS:
            k = int(TRIM * cnt)
            m = cnt - k
            R = _fen_kth(tree, m, top)
            lo1 = max(0, t - W - GAP)
            hi1 = max(0, t - GAP)
            lo2 = min(T, t + GAP + 1)
            hi2 = min(T, t + W + GAP + 1)
            acc = _msum(r2, key, lo1, hi1, R) + _msum(r2, key, lo2, hi2, R)
            s = math.sqrt(acc / m) * TRIM_C
        elif cnt2 >= MIN_CELLS:
            s = MAD_C * _flank_mad(tree2, top2, vs, cnt2)
            n_mad += 1
        else:
            s = chan
        out[t] = s if s > floor else floor
    return chan, n_mad


@njit(cache=True, parallel=True)
def _scale_all_t1(RA, OK, OKA, W, FB, S, CH, NM):
    T, C = RA.shape
    for c in prange(C):
        ra = RA[:, c].copy()
        ok = OK[:, c].copy()
        oka = OKA[:, c].copy()
        out = np.empty(T)
        ch, nm = _scale_1d_t1(ra, ok, oka, W, FB[c], out)
        CH[c] = ch
        NM[c] = nm
        S[:, c] = out


# ------------------------------------------------------------------------------------------------------- helpers
def _as2d(a):
    a = np.asarray(a)
    return (a[:, None], True) if a.ndim == 1 else (a, False)


def _counted(v, obs, cand):
    ok = np.asarray(obs, bool).reshape(v.shape) & np.isfinite(v)
    if cand is not None:
        ok = ok & ~np.asarray(cand, bool).reshape(v.shape)
    return ok


def trimmed_rms(v):
    """channel-level rule on a 1-D array of counted values (NaN if empty)"""
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    return float(_trimmed_rms_sorted_sq(np.sort(v * v))) if v.size else float("nan")


# -------------------------------------------------------------------------------------------------------- public
def local_scale(r, obs, W, cand=None, trust=None, info=None, mad_all=False):

    R, one = _as2d(np.asarray(r, np.float64))
    T, C = R.shape
    OK = _counted(R, obs, cand)
    OKo = _counted(R, obs, None)
    if trust is not None:
        OKA = OKo if mad_all else OK  # the MAD rule's flank cells
        OK = OK & np.asarray(trust, bool).reshape(R.shape)
        FB = np.array(
            [
                (
                    np.nan
                    if OK[:, c].any()
                    else (
                        trimmed_rms(R[OKA[:, c], c])
                        if OKA[:, c].any()
                        else (trimmed_rms(R[OKo[:, c], c]) if OKo[:, c].any() else np.nan)
                    )
                )
                for c in range(C)
            ]
        )
        S = np.empty((T, C))
        CH = np.empty(C)
        NM = np.zeros(C, np.int64)
        _scale_all_t1(
            np.ascontiguousarray(np.where(OKA, R, 0.0)),
            np.ascontiguousarray(OK),
            np.ascontiguousarray(OKA),
            int(W),
            FB,
            S,
            CH,
            NM,
        )
        if info is not None:
            info["n_mad"] = info.get("n_mad", 0) + int(NM.sum())
        return S[:, 0] if one else S
    FB = np.array(
        [
            trimmed_rms(R[OKo[:, c], c]) if not OK[:, c].any() and OKo[:, c].any() else np.nan
            for c in range(C)
        ]
    )
    S = np.empty((T, C))
    CH = np.empty(C)
    _scale_all(np.ascontiguousarray(np.where(OK, R, 0.0)), np.ascontiguousarray(OK), int(W), FB, S, CH)
    return S[:, 0] if one else S


def flank_rho(z_blk, obs, W=W_BLK, cand=None):

    Z, one = _as2d(np.asarray(z_blk, np.float64))
    T, C = Z.shape
    OK = _counted(Z, obs, cand)
    RH = np.empty((T, C))
    _rho_all(np.ascontiguousarray(np.where(OK, Z, 0.0)), np.ascontiguousarray(OK), int(W), RH)
    return RH[:, 0] if one else RH


def flank_cells(t, T, W):
    """(test hook) sorted indices of the flank of cell t, before the counted-cell filter"""
    left = np.arange(max(0, t - W - GAP), max(0, t - GAP))
    right = np.arange(min(T, t + GAP + 1), min(T, t + W + GAP + 1))
    return np.concatenate([left, right])


def standardize(r, s, obs):
    """z = r / s on observed finite cells, NaN elsewhere"""
    r = np.asarray(r, np.float64)
    ok = np.asarray(obs, bool) & np.isfinite(r) & np.isfinite(s)
    return np.where(ok, r / np.where(ok, s, 1.0), np.nan)
