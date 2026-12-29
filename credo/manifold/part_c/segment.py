"""CREDO C5: typed segmentation by optimal partitioning with PELT pruning (numba), segment posteriors, peeling.

Per channel and candidate region the DP solves
    F(t) = min( F(t-1) + clean(t-1),  min_m min_s F(s) + C_m(s..t) + beta_m )
on the AR(1)-whitened residual u (scan.whiten) with scale sigma_w. All costs are in nats (sums of squares / (2 sigma_w^2)):
    clean  sum u^2                                   level  min_c sum (u - c)^2   (DISC: c in (1-phi) * {L_i - L_j})
    ramp   min_{a,b} sum (u - a - b (t-s))^2         gain   min_a sum (u - a hw)^2,  h = ghat_raw / q (raw-unit gain)
    var    min_{s>=0} sum u^2/(2(sw^2+s^2)) + 1/2 log(1+s^2/sw^2)  ->  s^2 = max(0, mean u^2 - sw^2)
    stuck  0 if every first difference of the observed x in the segment is exactly 0, else +inf
    shift  min_{l in -16..16, l != 0} sum (u^l)^2,  u^l = whitened (x_t - ghat_{t-l})  (series edge: ghat_t)
Missing cells contribute 0 to every cost. Every cost is an exact minimum over a parameter set that does not depend on the
segment, hence superadditive (C(s:t') >= C(s:t) + C(t:t')); PELT drops candidate (s, m) once F(s) + C_m(s:t) > F(t)
(+ tiny tolerance) and, because a type-m continuation needs >= minlen_m cells, only from time t + minlen_m on. Strict
'>' and identical evaluation order make PELT return exactly the full-DP segmentation (tests/test_part_c.py).
Penalties beta_m = kappa log(T_total) (1 + p_m), SHIFT x2, CLEAN 0 (times optional per-type multipliers, S3).
"""

import math
from typing import NamedTuple

import numpy as np
from numba import njit, prange

from ..common import BOUND, CONT, COUNT, DISC
from .scan import SIGMA_FLOOR, _whiten_1d, scan_1d, whiten  # noqa: F401  (whiten re-exported)

CLEAN, LEVEL, RAMP, GAIN, VAR, STUCK, SHIFT = range(7)
TYPE_NAMES = ("clean", "level", "ramp", "gain", "var", "stuck", "shift")
TYPE_ID = {n: i for i, n in enumerate(TYPE_NAMES)}
NPAR = np.array([0, 1, 2, 1, 1, 1, 1], np.int64)
PFAC = np.array([0.0, 2.0, 3.0, 2.0, 2.0, 2.0, 4.0])  # beta_m / (kappa log T): (1 + p_m), SHIFT x2
MINLEN = np.array([1, 1, 16, 16, 16, 8, 32], np.int64)
MAXLEN = 4096
LAGS = np.array([l for l in range(-16, 17) if l != 0], np.int64)
ALLOWED = {
    CONT: (LEVEL, RAMP, GAIN, VAR, STUCK, SHIFT),
    DISC: (LEVEL, STUCK),
    COUNT: (LEVEL, RAMP, VAR),
    BOUND: (LEVEL, GAIN, VAR, SHIFT),
}
KAPPA_NULL = 0.5
MIN_NULL = 20
_BIG = np.iinfo(np.int64).max


class Seg(NamedTuple):
    c: int
    s: int
    e: int  # exclusive
    type: str  # 'level', 'ramp', 'gain', 'var', 'stuck', 'shift'
    params: dict  # json-serialisable; always has fold, kappa, logT, n_obs (+ type-specific LS estimates)
    Lam: float  # C_clean - C_type on the segment (whitened, nats)


# ----------------------------------------------------------------------------------------------------------- numba core
@njit(cache=True)
def _build(a, b, blo, x, g, ok, phi, hc, lags):
    """prefix sums of one region [a, b) of a channel; whitening continues from cell t-1 iff t-1 >= blo and observed.
    Pf[:, k]: sum u, u^2, i*u, hw^2, u*hw;  Pi[:, k]: n_obs, sum i, sum i^2, #nonzero first differences of observed x;
    SL[:, j]: sum (u^{l_j})^2;  nxt[i]: first observed local index >= i."""
    n = b - a
    T = x.shape[0]
    NL = lags.shape[0]
    pw = math.sqrt(max(1.0 - phi * phi, 0.0))
    Pf = np.zeros((n + 1, 5))
    Pi = np.zeros((n + 1, 4), np.int64)
    SL = np.zeros((n + 1, NL))
    nxt = np.empty(n + 1, np.int64)
    have_last = False
    last = 0.0
    for i in range(n):
        t = a + i
        for k in range(5):
            Pf[i + 1, k] = Pf[i, k]
        for k in range(4):
            Pi[i + 1, k] = Pi[i, k]
        for j in range(NL):
            SL[i + 1, j] = SL[i, j]
        if not ok[t]:
            continue
        rt = x[t] - g[t]
        ht = g[t] + hc
        cont = t - 1 >= blo and t >= 1 and ok[t - 1]
        if cont:
            ut = rt - phi * (x[t - 1] - g[t - 1])
            hwt = ht - phi * (g[t - 1] + hc)
        else:
            ut = pw * rt
            hwt = pw * ht
        Pf[i + 1, 0] += ut
        Pf[i + 1, 1] += ut * ut
        Pf[i + 1, 2] += i * ut
        Pf[i + 1, 3] += hwt * hwt
        Pf[i + 1, 4] += ut * hwt
        Pi[i + 1, 0] += 1
        Pi[i + 1, 1] += i
        Pi[i + 1, 2] += i * i
        if have_last and x[t] != last:
            Pi[i + 1, 3] += 1
        have_last = True
        last = x[t]
        for j in range(NL):
            l = lags[j]
            k0 = t - l
            gk = g[k0] if (k0 >= 0 and k0 < T) else g[t]
            rl = x[t] - gk
            if cont:
                k1 = t - 1 - l
                gk1 = g[k1] if (k1 >= 0 and k1 < T) else g[t - 1]
                ul = rl - phi * (x[t - 1] - gk1)
            else:
                ul = pw * rl
            SL[i + 1, j] += ul * ul
    nxt[n] = n
    for i in range(n - 1, -1, -1):
        nxt[i] = i if ok[a + i] else nxt[i + 1]
    return Pf, Pi, SL, nxt


@njit(cache=True)
def _cost(m, s, e, Pf, Pi, SL, nxt, cset, sw2):
    """cost (nats) of type m on local cells [s, e)"""
    nn = Pi[e, 0] - Pi[s, 0]
    if nn <= 0:
        return 0.0
    if m == 5:  # STUCK
        f = nxt[s]
        if f >= e:
            return 0.0
        return 0.0 if Pi[e, 3] - Pi[f + 1, 3] == 0 else np.inf
    Sy = Pf[e, 0] - Pf[s, 0]
    Syy = Pf[e, 1] - Pf[s, 1]
    if m == 0:
        res = Syy
    elif m == 1:  # LEVEL
        if cset.shape[0] == 0:
            res = Syy - Sy * Sy / nn
        else:
            mu = Sy / nn
            lo = 0
            hi = cset.shape[0]
            while lo < hi:  # first index with cset >= mu
                mid = (lo + hi) // 2
                if cset[mid] < mu:
                    lo = mid + 1
                else:
                    hi = mid
            best = np.inf
            for k in range(lo - 1, lo + 1):
                if k >= 0 and k < cset.shape[0]:
                    c = cset[k]
                    v = Syy - 2.0 * c * Sy + nn * c * c
                    if v < best:
                        best = v
            res = best
    elif m == 2:  # RAMP
        dS1 = Pi[e, 1] - Pi[s, 1]
        dS2 = Pi[e, 2] - Pi[s, 2]
        S1 = dS1 - s * nn
        S2 = dS2 - 2 * s * dS1 + s * s * nn
        fS1 = float(S1)
        Sty = (Pf[e, 2] - Pf[s, 2]) - s * Sy
        Sxx = float(S2) - fS1 * fS1 / nn
        Sxy = Sty - fS1 * Sy / nn
        res = Syy - Sy * Sy / nn
        if Sxx > 1e-9:
            res -= Sxy * Sxy / Sxx
    elif m == 3:  # GAIN
        Shh = Pf[e, 3] - Pf[s, 3]
        Suh = Pf[e, 4] - Pf[s, 4]
        res = Syy
        if Shh > 1e-300:
            res -= Suh * Suh / Shh
    elif m == 4:  # VAR
        v = Syy / nn
        if v > sw2:
            return 0.5 * nn * (1.0 + math.log(v / sw2))
        res = Syy
    else:  # SHIFT
        res = np.inf
        for j in range(SL.shape[1]):
            dd = SL[e, j] - SL[s, j]
            if dd < res:
                res = dd
    if res < 0.0:
        res = 0.0
    return res / (2.0 * sw2)


@njit(cache=True)
def _shift_arg(s, e, SL):
    best = np.inf
    bj = 0
    for j in range(SL.shape[1]):
        dd = SL[e, j] - SL[s, j]
        if dd < best:
            best = dd
            bj = j
    return bj


@njit(cache=True)
def _dp(n, Pf, Pi, SL, nxt, cset, sw2, allowed, betas, minlen, maxlen, prune):
    """PELT (prune=True) or plain candidate scan without pruning; returns F, back_s, back_m"""
    F = np.empty(n + 1)
    F[0] = 0.0
    bs = np.empty(n + 1, np.int64)
    bm = np.empty(n + 1, np.int64)
    cap = min(n, maxlen) + 2
    cs = np.empty((7, cap), np.int64)
    cx = np.empty((7, cap), np.int64)
    cv = np.empty((7, cap))
    cnt = np.zeros(7, np.int64)
    inv = 1.0 / (2.0 * sw2)
    for t in range(1, n + 1):
        best = F[t - 1] + (Pf[t, 1] - Pf[t - 1, 1]) * inv
        bsel = t - 1
        msel = 0
        for m in range(1, 7):
            if not allowed[m]:
                continue
            sn = t - minlen[m]
            if sn >= 0:
                cs[m, cnt[m]] = sn
                cx[m, cnt[m]] = _BIG
                cnt[m] += 1
            bt = betas[m]
            for k in range(cnt[m]):
                s = cs[m, k]
                lb = F[s] + bt
                if lb >= best:  # cost >= 0: cannot be strictly better; keep lower bound for pruning
                    cv[m, k] = lb
                    continue
                v = lb + _cost(m, s, t, Pf, Pi, SL, nxt, cset, sw2)
                cv[m, k] = v
                if v < best:
                    best = v
                    bsel = s
                    msel = m
        F[t] = best
        bs[t] = bsel
        bm[t] = msel
        thr = best + 1e-9 * (1.0 + abs(best))
        lo = t + 1 - maxlen
        for m in range(1, 7):
            if not allowed[m]:
                continue
            j = 0
            for k in range(cnt[m]):
                s = cs[m, k]
                if s < lo:
                    continue
                ex = cx[m, k]
                if prune:
                    if ex == _BIG and cv[m, k] - betas[m] > thr:
                        ex = t + minlen[m]
                    if ex <= t + 1:
                        continue
                cs[m, j] = s
                cx[m, j] = ex
                j += 1
            cnt[m] = j
    return F, bs, bm


@njit(cache=True)
def _full_dp(n, Pf, Pi, SL, nxt, cset, sw2, allowed, betas, minlen, maxlen):
    """reference optimal partitioning, no pruning, no bounds"""
    F = np.empty(n + 1)
    F[0] = 0.0
    bs = np.empty(n + 1, np.int64)
    bm = np.empty(n + 1, np.int64)
    inv = 1.0 / (2.0 * sw2)
    for t in range(1, n + 1):
        best = F[t - 1] + (Pf[t, 1] - Pf[t - 1, 1]) * inv
        bsel = t - 1
        msel = 0
        for m in range(1, 7):
            if not allowed[m]:
                continue
            for s in range(max(0, t - maxlen), t - minlen[m] + 1):
                v = F[s] + betas[m] + _cost(m, s, t, Pf, Pi, SL, nxt, cset, sw2)
                if v < best:
                    best = v
                    bsel = s
                    msel = m
        F[t] = best
        bs[t] = bsel
        bm[t] = msel
    return F, bs, bm


@njit(cache=True)
def _backtrack(n, bs, bm, Pf, Pi, SL, nxt, cset, sw2):
    """non-clean segments (local s, e, m, Lam, shift-lag index), in time order"""
    ss = np.empty(n, np.int64)
    ee = np.empty(n, np.int64)
    mm = np.empty(n, np.int64)
    ll = np.empty(n)
    aa = np.zeros(n, np.int64)
    k = 0
    t = n
    while t > 0:
        s = bs[t]
        m = bm[t]
        if m != 0:
            ss[k] = s
            ee[k] = t
            mm[k] = m
            ll[k] = _cost(0, s, t, Pf, Pi, SL, nxt, cset, sw2) - _cost(
                m, s, t, Pf, Pi, SL, nxt, cset, sw2
            )
            if m == 6:
                aa[k] = _shift_arg(s, t, SL)
            k += 1
        t = s
    o = np.arange(k - 1, -1, -1)
    return ss[o], ee[o], mm[o], ll[o], aa[o]


@njit(cache=True)
def _one_region(a, b, blo, x, g, ok, phi, sw, hc, allowed, cset, betas, minlen, maxlen, lags, mode):
    """mode 0: PELT, 1: no pruning (same code path), 2: reference full DP. returns segs (global s, e), types, Lam, lag
    index, and F(n)"""
    Pf, Pi, SL, nxt = _build(a, b, blo, x, g, ok, phi, hc, lags)
    n = b - a
    sw2 = sw * sw
    if mode == 2:
        F, bs, bm = _full_dp(n, Pf, Pi, SL, nxt, cset, sw2, allowed, betas, minlen, maxlen)
    else:
        F, bs, bm = _dp(n, Pf, Pi, SL, nxt, cset, sw2, allowed, betas, minlen, maxlen, mode == 0)
    ss, ee, mm, ll, aa = _backtrack(n, bs, bm, Pf, Pi, SL, nxt, cset, sw2)
    return ss + a, ee + a, mm, ll, aa, F[n]


@njit(cache=True, parallel=True)
def _run_regions(
    ta,
    tb,
    tblo,
    x,
    g,
    ok,
    phi,
    sw,
    hc,
    allowed,
    cset,
    betas,
    minlen,
    maxlen,
    lags,
    out_end,
    out_type,
    out_lam,
    out_aux,
):
    """all regions of one channel in parallel; writes at each non-clean segment start: end, type, Lam, lag index"""
    for k in prange(ta.shape[0]):
        ss, ee, mm, ll, aa, _ = _one_region(
            ta[k], tb[k], tblo[k], x, g, ok, phi, sw, hc, allowed, cset, betas, minlen, maxlen, lags, 0
        )
        for j in range(ss.shape[0]):
            out_end[ss[j]] = ee[j]
            out_type[ss[j]] = mm[j]
            out_lam[ss[j]] = ll[j]
            out_aux[ss[j]] = aa[j]


# -------------------------------------------------------------------------------------------------- channel set-up
def _allowed_mask(ctype):
    al = np.zeros(7, np.bool_)
    for m in ALLOWED.get(int(ctype), ALLOWED[CONT]):
        al[m] = True
    return al


def _betas(kappa, T_total, beta_mult=None):
    b = float(kappa) * math.log(max(float(T_total), 2.0)) * PFAC
    if beta_mult is not None:
        if isinstance(beta_mult, dict):
            mult = np.ones(7)
            for k, v in beta_mult.items():
                mult[TYPE_ID[k] if isinstance(k, str) else int(k)] = float(v)
        else:
            mult = np.broadcast_to(np.asarray(beta_mult, np.float64), (7,))
        b = b * mult
    return np.ascontiguousarray(b, np.float64)


def level_diffs(levels):
    """sorted unique nonzero differences between DISC levels (scaled)"""
    lv = np.unique(np.asarray(levels, np.float64))
    if lv.size < 2:
        return np.zeros(0)
    d = (lv[:, None] - lv[None, :]).ravel()
    return np.unique(d[d != 0])


def _cset(ctype, levels, phi):
    if int(ctype) != DISC or levels is None:
        return np.zeros(0)
    return np.ascontiguousarray((1.0 - phi) * level_diffs(levels))


def _sw(sigma_w):
    return max(float(sigma_w), SIGMA_FLOOR) if np.isfinite(sigma_w) else SIGMA_FLOOR


class _Chan:
    """contiguous per-channel arrays + DP parameters"""

    def __init__(self, x, ghat, ok, phi, sigma_w, med, q, ctype, levels, kappa, T_total, beta_mult=None):
        ghat = np.asarray(ghat, np.float64)
        ok = np.asarray(ok, bool) & np.isfinite(x) & np.isfinite(ghat)
        self.x = np.ascontiguousarray(np.where(ok, x, 0.0), np.float64)
        self.g = np.ascontiguousarray(np.nan_to_num(ghat), np.float64)
        self.ok = np.ascontiguousarray(ok, np.bool_)
        self.phi = float(np.clip(phi if np.isfinite(phi) else 0.0, 0.0, 0.95))
        self.sw = _sw(sigma_w)
        self.hc = float(med) / float(q)
        self.allowed = _allowed_mask(ctype)
        self.cset = _cset(ctype, levels, self.phi)
        self.betas = _betas(kappa, T_total, beta_mult)

    def run(self, ta, tb, tblo, maxlen=MAXLEN):
        T = len(self.x)
        out_end = np.full(T, -1, np.int64)
        out_type = np.zeros(T, np.int8)
        out_lam = np.zeros(T)
        out_aux = np.zeros(T, np.int64)
        if len(ta):
            _run_regions(
                np.asarray(ta, np.int64),
                np.asarray(tb, np.int64),
                np.asarray(tblo, np.int64),
                self.x,
                self.g,
                self.ok,
                self.phi,
                self.sw,
                self.hc,
                self.allowed,
                self.cset,
                self.betas,
                MINLEN,
                int(maxlen),
                LAGS,
                out_end,
                out_type,
                out_lam,
                out_aux,
            )
        st = np.flatnonzero(out_end >= 0)
        return st, out_end[st], out_type[st].astype(np.int64), out_lam[st], out_aux[st]

    def region(self, a, b, blo, mode=0, maxlen=MAXLEN):
        return _one_region(
            int(a),
            int(b),
            int(blo),
            self.x,
            self.g,
            self.ok,
            self.phi,
            self.sw,
            self.hc,
            self.allowed,
            self.cset,
            self.betas,
            MINLEN,
            int(maxlen),
            LAGS,
            int(mode),
        )


# ------------------------------------------------------------------------------------------- segment parameters
def seg_params(m, s, e, x, ghat, ok, med, q, sigma, levels=None, ctype=CONT, x_raw=None):
    """least-squares estimates on the UNWHITENED residual / raw values (for writeback). m: type id"""
    sl = slice(s, e)
    o = ok[sl]
    xs = x[sl][o]
    gs = ghat[sl][o]
    rs = xs - gs
    tt = np.arange(s, e)[o] - s
    p = {"n_obs": int(o.sum())}
    if rs.size == 0:
        return p
    if m == LEVEL:
        mu = float(rs.mean())
        if int(ctype) == DISC and levels is not None:
            D = level_diffs(levels)
            if D.size:
                mu = float(D[np.argmin(np.abs(D - mu))])
        p["mu"] = mu
    elif m == RAMP:
        if rs.size >= 2 and np.ptp(tt) > 0:
            A = np.column_stack([np.ones(rs.size), tt.astype(np.float64)])
            coef = np.linalg.lstsq(A, rs, rcond=None)[0]
            p["a"], p["b"] = float(coef[0]), float(coef[1])
        else:
            p["a"], p["b"] = float(rs.mean()), 0.0
    elif m == GAIN:
        xr = (xs * q + med) if x_raw is None else x_raw[sl][o]
        gr = gs * q + med
        den = float(np.dot(gr, gr))
        p["a"] = float(np.dot(xr, gr) / den - 1.0) if den > 0 else 0.0
    elif m == VAR:
        p["s2"] = float(max(0.0, np.mean(rs * rs) - float(sigma) ** 2))
    elif m == STUCK:
        p["v"] = float(x_raw[sl][o][0]) if x_raw is not None else float(xs[0] * q + med)
    elif m == SHIFT:
        T = len(x)
        idx = np.arange(s, e)[o]
        best, bl = np.inf, int(LAGS[0])
        for l in LAGS:
            k = idx - l
            gk = np.where((k >= 0) & (k < T), ghat[np.clip(k, 0, T - 1)], ghat[idx])
            v = float(np.sum((xs - gk) ** 2))
            if v < best:
                best, bl = v, int(l)
        p["lag"] = bl
    return p


def _make_segs(c, st, en, ty, lam, aux, chan_args, extra):
    x, ghat, ok, med, q, sigma, levels, ctype, x_raw = chan_args
    out = []
    for s, e, m, L, a in zip(st, en, ty, lam, aux):
        p = seg_params(int(m), int(s), int(e), x, ghat, ok, med, q, sigma, levels, ctype, x_raw)
        if int(m) == SHIFT:
            p["lag_w"] = int(LAGS[int(a)])
        p.update(extra)
        out.append(Seg(int(c), int(s), int(e), TYPE_NAMES[int(m)], p, float(L)))
    return out


# --------------------------------------------------------------------------------------------- public: low level
def runs_of(mask):
    """contiguous True runs of a 1-D bool array -> (starts, ends_excl)"""
    m = np.asarray(mask, bool)
    d = np.diff(np.concatenate([[0], m.view(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def block_ids(mask):
    """(T,) int64 id of the contiguous True run containing each cell, -1 outside"""
    m = np.asarray(mask, bool)
    s, e = runs_of(m)
    blk = np.full(m.shape[0], -1, np.int64)
    for i, (a, b) in enumerate(zip(s, e)):
        blk[a:b] = i
    return blk


def segment_region(
    c,
    s0,
    e0,
    x,
    ghat,
    obs,
    phi,
    sigma_w,
    med,
    q,
    ctype,
    levels,
    kappa,
    T_total,
    blo=None,
    sigma=None,
    x_raw=None,
    beta_mult=None,
    prune=True,
    maxlen=MAXLEN,
    extra=None,
):
    """C5 on one region [s0, e0) of channel c (1-D arrays of the channel, scaled). Whitening continues across s0 unless
    blo (block start) = s0. Returns list of Seg (non-clean only)."""
    ok = np.asarray(obs, bool) & np.isfinite(x)
    ch = _Chan(x, ghat, ok, phi, sigma_w, med, q, ctype, levels, kappa, T_total, beta_mult)
    ss, ee, mm, ll, aa, _ = ch.region(s0, e0, s0 if blo is None else blo, 0 if prune else 1, maxlen)
    sig = sigma_w if sigma is None else sigma
    extra = dict({"kappa": float(kappa), "logT": math.log(max(float(T_total), 2.0))}, **(extra or {}))
    return _make_segs(
        c, ss, ee, mm, ll, aa, (ch.x, ch.g, ch.ok, med, q, sig, levels, ctype, x_raw), extra
    )


def full_dp(
    x,
    ghat,
    obs,
    phi,
    sigma_w,
    med,
    q,
    ctype,
    levels,
    kappa,
    T_total,
    s0=0,
    e0=None,
    blo=None,
    beta_mult=None,
    maxlen=MAXLEN,
    mode=2,
):
    """reference DP (mode 2 = textbook O(n * maxlen) recursion; 0 = PELT) on region [s0, e0); returns
    (list of (s, e, type_name), F_n, Lam array)"""
    ok = np.asarray(obs, bool) & np.isfinite(x)
    e0 = len(x) if e0 is None else e0
    ch = _Chan(x, ghat, ok, phi, sigma_w, med, q, ctype, levels, kappa, T_total, beta_mult)
    ss, ee, mm, ll, aa, Fn = ch.region(s0, e0, s0 if blo is None else blo, mode, maxlen)
    return [(int(a), int(b), TYPE_NAMES[int(m)]) for a, b, m in zip(ss, ee, mm)], float(Fn), ll


def segment_costs(
    x, ghat, obs, phi, sigma_w, med, q, s, e, a=0, b=None, blo=None, ctype=CONT, levels=None
):
    """all type costs (nats) of global cells [s, e) inside region [a, b) (test hook)"""
    ok = np.asarray(obs, bool) & np.isfinite(x)
    b = len(x) if b is None else b
    ch = _Chan(x, ghat, ok, phi, sigma_w, med, q, ctype, levels, 1.0, 100)
    Pf, Pi, SL, nxt = _build(a, b, a if blo is None else blo, ch.x, ch.g, ch.ok, ch.phi, ch.hc, LAGS)
    return {
        TYPE_NAMES[m]: float(_cost(m, s - a, e - a, Pf, Pi, SL, nxt, ch.cset, ch.sw**2))
        for m in range(7)
    }


def segment_channel(
    c,
    x,
    ghat,
    obs,
    regions,
    phi,
    sigma_w,
    med,
    q,
    ctype,
    levels,
    kappa,
    T_total,
    sigma=None,
    x_raw=None,
    beta_mult=None,
    region_blo=None,
    extra=None,
    maxlen=MAXLEN,
):
    """C5 on all candidate regions [(s, e)] of one channel (parallel over regions). region_blo: block start per region
    (default: whitening continues from the cell before each region)."""
    ok = np.asarray(obs, bool) & np.isfinite(x)
    ch = _Chan(x, ghat, ok, phi, sigma_w, med, q, ctype, levels, kappa, T_total, beta_mult)
    ta = np.array([r[0] for r in regions], np.int64)
    tb = np.array([r[1] for r in regions], np.int64)
    tblo = np.zeros(len(ta), np.int64) if region_blo is None else np.asarray(region_blo, np.int64)
    st, en, ty, lam, aux = ch.run(ta, tb, tblo, maxlen)
    sig = sigma_w if sigma is None else sigma
    extra = dict({"kappa": float(kappa), "logT": math.log(max(float(T_total), 2.0))}, **(extra or {}))
    return _make_segs(
        c, st, en, ty, lam, aux, (ch.x, ch.g, ch.ok, med, q, sig, levels, ctype, x_raw), extra
    )


# ------------------------------------------------------------------------------------------- public: ctx wrappers
def fold_blocks(ctx, fold_id):
    """(T,) block ids of the contiguous runs of ctx.fold == fold_id (-1 elsewhere)"""
    return block_ids(np.asarray(ctx.fold) == fold_id)


def segment_fold(ctx, r, ghat, sig, phi, sigw, kappa, fold_id, beta_mult=None, channels=None):
    """C4 + C5 on every contiguous block of ctx.fold == fold_id (each block is its own series; segments never cross a
    block boundary). r: (T,C) scaled residual (accepted for interface symmetry; recomputed as X - ghat on observed
    cells, identical); ghat: (T,C) scaled prediction; sig, phi, sigw: (C,) (a channel with non-finite sig / sigw is
    skipped). Returns the non-clean segments (list of Seg, params json-serialisable, incl. fold / kappa / logT).
    """
    blk = fold_blocks(ctx, fold_id)
    bst = np.full(ctx.T, -1, np.int64)
    s_, e_ = runs_of(blk >= 0)
    for a, b in zip(s_, e_):
        bst[a:b] = a
    segs = []
    T_total = ctx.T
    for c in range(ctx.C) if channels is None else channels:
        if not (np.isfinite(sigw[c]) and np.isfinite(sig[c])):
            continue  # no residual scale (no validation anchors): judged clean
        ok = ctx.obs[:, c] & np.isfinite(ctx.X[:, c]) & np.isfinite(ghat[:, c])
        rc = np.where(ok, ctx.X[:, c] - ghat[:, c], 0.0)
        u = _whiten_1d(
            np.ascontiguousarray(rc), np.ascontiguousarray(ok), blk, float(np.clip(phi[c], 0, 0.95))
        )
        rs, re, rb = scan_1d(u, rc, ok, blk, sigw[c], sig[c])
        if len(rs) == 0:
            continue
        lv = ctx.levels[c] if ctx.levels is not None else None
        segs += segment_channel(
            c,
            ctx.X[:, c],
            ghat[:, c],
            ok,
            list(zip(rs, re)),
            phi[c],
            sigw[c],
            ctx.med[c],
            ctx.q[c],
            int(ctx.ctype[c]),
            lv,
            kappa,
            T_total,
            sigma=sig[c],
            x_raw=ctx.X_raw[:, c],
            beta_mult=beta_mult,
            region_blo=rb,
            extra={"fold": int(fold_id)},
        )
    return segs


# ------------------------------------------------------------------------------------------------------- posterior
def _local_fdr_fallback(values, null_values=None, center_frac=0.8):
    """TEMPORARY private stand-in for part_a.lfdr.local_fdr (same signature): empirical-null Gaussian-KDE ratio
    f0(v) / f(v) (pi0 = 1, conservative), common Silverman bandwidth, clipped to [0, 1]. Without a null: central
    matching of a normal to the lower center_frac of the values."""
    v = np.asarray(values, np.float64)
    if v.size == 0:
        return np.zeros(0)
    if null_values is None:
        k = max(2, int(center_frac * v.size))
        cen = np.sort(v)[:k]
        m0 = np.median(cen)
        s0 = 1.4826 * np.median(np.abs(cen - m0)) or (np.std(cen) or 1.0)
        n0 = m0 + s0 * np.random.default_rng(0).standard_normal(400)
    else:
        n0 = np.asarray(null_values, np.float64)
    if n0.size == 0:
        return np.zeros(v.size)
    pool = np.concatenate([v, n0])
    sd = np.std(pool)
    iqr = np.subtract(*np.percentile(pool, [75, 25])) / 1.349
    sc = min(sd, iqr) if iqr > 0 else sd
    h = max(0.9 * (sc if sc > 0 else 1.0) * pool.size**-0.2, 1e-6 * (1.0 + np.abs(pool).max()))

    def kde(at, pts):
        out = np.empty(at.size)
        for i0 in range(0, at.size, 2048):
            z = (at[i0 : i0 + 2048, None] - pts[None, :]) / h
            out[i0 : i0 + 2048] = np.exp(-0.5 * z * z).mean(1)
        return out

    f0 = kde(v, n0)
    f = kde(v, v)
    return np.clip(np.divide(f0, f, out=np.ones_like(f0), where=f > 0), 0.0, 1.0)


LFDR_SOURCE = {"last": None}


def _get_local_fdr():
    try:
        from ..part_a.lfdr import local_fdr  # noqa: WPS433 (lazy: written in parallel by part A)

        src = "part_a"
    except Exception:  # pragma: no cover - depends on part A progress
        local_fdr, src = _local_fdr_fallback, "fallback"
    LFDR_SOURCE["last"] = src

    def lfdr(values, null_values):
        # on log(Lambda): lfdr is invariant to monotone transforms, and the log tames the heavy right tail of Lambda
        # (true errors reach 1e3-1e5) that otherwise inflates the KDE bandwidth and smears the null near threshold
        values = np.log(np.maximum(np.asarray(values, np.float64), 1e-12))
        null_values = np.log(np.maximum(np.asarray(null_values, np.float64), 1e-12))
        if (
            values.size < 5
        ):  # part A returns lfdr = 1 for < 5 values; the KDE-ratio fallback handles any size
            return _local_fdr_fallback(values, null_values)
        return np.asarray(local_fdr(values, null_values), np.float64)

    return lfdr, src


def _exp_tail_null(z_all, thr, base, n=200):
    """deterministic synthetic null above thr: excess over the collection threshold `base` ~ Exp(lambda) fitted on all
    null samples (memoryless -> same law above thr); lambda = 2 (Lambda ~ chi2_1 / 2 per (1 + p) = 2) if < 5 samples
    """
    e = np.asarray(z_all, np.float64) - base
    e = e[np.isfinite(e) & (e >= 0)]
    lam = 1.0 / e.mean() if (e.size >= 5 and e.mean() > 0) else 2.0
    qs = (np.arange(n) + 0.5) / n
    return thr - np.log1p(-qs) / lam


def posterior(segs, nulls, min_null=MIN_NULL, kappa_null=KAPPA_NULL):
    """p_j = 1 - local fdr of Lam_j against the validation-anchor null of its fold. nulls: {fold_id: {type_name: Lam
    array}} (or a single null dict). The null (collected at kappa_null) is truncated at the segment's own selection
    threshold kappa log T (1 + p_m) (every selected segment has Lam >= beta_m), so null and observed Lam live on the
    same support. Types with >= min_null truncated null samples use their own null on raw Lam; the rest pool all types
    on Lam / (1 + p_m) (SHIFT: / 4); if the pooled truncated null is still < min_null, a fitted exponential tail is used.
    lfdr = part_a.lfdr.local_fdr (empirical-null branch) for >= 5 values, else the private KDE-ratio fallback.
    """
    n = len(segs)
    p = np.zeros(n)
    if n == 0:
        return p
    lfdr, _src = _get_local_fdr()
    if isinstance(nulls, dict) and nulls and all(isinstance(k, str) for k in nulls):
        nulls = {None: nulls}
    groups = {}
    for i, sg in enumerate(segs):
        f = sg.params.get("fold")
        key = (f if f in nulls else (None if None in nulls else next(iter(nulls)))) if nulls else None
        groups.setdefault(
            (key, sg.params.get("kappa", kappa_null), sg.params.get("logT", 1.0)), []
        ).append(i)
    for (key, kap, logT), idx in groups.items():
        nd = (nulls or {}).get(key, {}) or {}
        idx = np.asarray(idx)
        ty = np.array([TYPE_ID[segs[i].type] for i in idx])
        lam = np.array([segs[i].Lam for i in idx], np.float64)
        thr_std = float(kap) * float(logT)
        own = np.zeros(idx.size, bool)
        for m in np.unique(ty):
            n0 = np.asarray(nd.get(TYPE_NAMES[m], []), np.float64)
            n0 = n0[n0 >= thr_std * PFAC[m]]
            sel = ty == m
            if n0.size >= min_null and sel.sum() >= 5:
                p[idx[sel]] = 1.0 - np.asarray(lfdr(lam[sel], n0), np.float64)
                own |= sel
        if own.all():
            continue
        z = lam / PFAC[ty]
        z_null = np.concatenate(
            [np.asarray(nd.get(TYPE_NAMES[m], []), np.float64) / PFAC[m] for m in range(1, 7)]
        )
        zt = z_null[z_null >= thr_std]
        if zt.size < min_null:
            zt = _exp_tail_null(z_null, thr_std, float(kappa_null) * float(logT))
        lf = np.asarray(lfdr(z, zt), np.float64)
        p[idx[~own]] = 1.0 - lf[~own]
    return np.clip(p, 0.0, 1.0)


def peel_select(segs, p, rho=0.3, p_min=0.5):
    """C5 peeling: among segments with p >= p_min, the top ceil(rho * n) by Lam (at least one if any)."""
    p = np.asarray(p, np.float64)
    el = [i for i in range(len(segs)) if p[i] >= p_min]
    if not el:
        return []
    k = max(1, int(math.ceil(rho * len(el))))
    el.sort(key=lambda i: (-segs[i].Lam, i))
    return [segs[i] for i in el[:k]]


def segs_to_mask(segs, T, C, obs=None):
    """(T,C) bool mask of the cells covered by segs (restricted to obs if given)"""
    M = np.zeros((T, C), bool)
    for sg in segs:
        M[sg.s : sg.e, sg.c] = True
    return M & obs if obs is not None else M
