import math
from typing import NamedTuple

import numpy as np
from numba import njit, prange

from ..common import BOUND, CONT, COUNT, DISC
from .scan import regions_of

CLEAN, SPIKE, LEVEL, RAMP, GAIN, NOISE, STRUCT, STUCK, SHIFT = range(9)
TYPE_NAMES = ("clean", "spike", "level", "ramp", "gain", "noise", "struct", "stuck", "shift")
TYPE_ID = {n: i for i, n in enumerate(TYPE_NAMES)}
NT = 9
PM = np.array([0, 1, 1, 2, 1, 1, 1, 1, 1], np.float64)
MINLEN = np.array([1, 1, 4, 16, 16, 16, 64, 8, 32], np.int64)
MAXLEN = 4096
SPIKE_MAX = 3
LAGS = np.array([l for l in range(-16, 17) if l != 0], np.int64)
RET_SEARCH = 8
STUCK_MIN = 8
DISC_STUCK = (
    True  # spec (6) C5: DISC channels allow clean, level (incl. 1-3 cells, go-and-return) and stuck
)
STAIR_RULE = True
PLATEAU_MAX = 64
ALLOWED = {
    CONT: ("spike", "level", "ramp", "gain", "noise", "struct", "stuck", "shift"),
    BOUND: ("spike", "level", "gain", "noise", "struct", "shift"),
    COUNT: ("spike", "level", "ramp", "noise", "struct"),
    DISC: ("level", "stuck"),
}
# stats columns
_NS = 11
S_Z, S_MU, S_A, S_B, S_V, S_LAG, S_N, S_RHO, S_LEFF, S_AZ, S_BZ = range(_NS)
_BIG = np.iinfo(np.int64).max


class Seg2(NamedTuple):
    c: int
    s: int
    e: int  # exclusive
    type: str  # spike, level, ramp, gain, noise, struct, stuck, shift
    params: dict  # json-serialisable (see segment_all)
    Z: float


# ----------------------------------------------------------------------------------------------------- numba core
@njit(cache=True)
def _build(a, b, x, xo, g, zb, okb, zl, okl, sb, hc, lags, do_shift):
    """prefix sums of region [a, b) (local index i = t - a).
    Pf: 0 sum zb, 1 zb^2, 2 i*zb, 3 zl, 4 zl^2, 5 w^2, 6 zb*w, 7 zb/s, 8 1/s^2   (w = (g + hc) / s)
    Pi: 0 n_blk, 1 sum i (blk), 2 sum i^2 (blk), 3 n_loc, 4 #nonzero first differences of consecutive observed x
    SL[:, j]: sum ((x - g[t - l_j]) / s)^2 (blk cells);  nxt[i]: first observed local index >= i"""
    n = b - a
    T = x.shape[0]
    NL = lags.shape[0] if do_shift else 0
    Pf = np.zeros((n + 1, 9))
    Pi = np.zeros((n + 1, 5), np.int64)
    SL = np.zeros((n + 1, NL))
    nxt = np.empty(n + 1, np.int64)
    have_last = False
    last = 0.0
    for i in range(n):
        t = a + i
        for k in range(9):
            Pf[i + 1, k] = Pf[i, k]
        for k in range(5):
            Pi[i + 1, k] = Pi[i, k]
        for j in range(NL):
            SL[i + 1, j] = SL[i, j]
        if okb[t]:
            z = zb[t]
            inv = 1.0 / sb[t]
            w = (g[t] + hc) * inv
            Pf[i + 1, 0] += z
            Pf[i + 1, 1] += z * z
            Pf[i + 1, 2] += i * z
            Pf[i + 1, 5] += w * w
            Pf[i + 1, 6] += z * w
            Pf[i + 1, 7] += z * inv
            Pf[i + 1, 8] += inv * inv
            Pi[i + 1, 0] += 1
            Pi[i + 1, 1] += i
            Pi[i + 1, 2] += i * i
            for j in range(NL):
                k0 = t - lags[j]
                gk = g[k0] if (k0 >= 0 and k0 < T) else g[t]
                if not np.isfinite(gk):
                    gk = g[t]
                u = (x[t] - gk) * inv
                SL[i + 1, j] += u * u
        if okl[t]:
            Pf[i + 1, 3] += zl[t]
            Pf[i + 1, 4] += zl[t] * zl[t]
            Pi[i + 1, 3] += 1
        if xo[t]:
            if have_last and x[t] != last:
                Pi[i + 1, 4] += 1
            have_last = True
            last = x[t]
    nxt[n] = n
    for i in range(n - 1, -1, -1):
        nxt[i] = i if xo[a + i] else nxt[i + 1]
    return Pf, Pi, SL, nxt


@njit(cache=True)
def _returns(gs, ge, x, xo):
    """spike return rule on global cells [gs, ge)"""
    T = x.shape[0]
    hl = False
    hr = False
    left = 0.0
    right = 0.0
    k = gs - 1
    while k >= 0 and k >= gs - RET_SEARCH:
        if xo[k]:
            left = x[k]
            hl = True
            break
        k -= 1
    k = ge
    while k < T and k < ge + RET_SEARCH:
        if xo[k]:
            right = x[k]
            hr = True
            break
        k += 1
    if not hl and not hr:
        return False
    if not hl:
        left = right
    if not hr:
        right = left
    mid = 0.5 * (left + right)
    D = 0.0
    nn = 0
    for k in range(gs, ge):
        if xo[k]:
            D += abs(x[k] - mid)
            nn += 1
    if nn == 0:
        return False
    return abs(right - left) < 0.5 * D / nn


RL_W = 32
RL_K = 8
_NORL = np.zeros((0, 1))


@njit(cache=True)
def _robust_levels(x, tr):

    T = x.shape[0]
    out = np.full((2, T + 1), np.nan)
    buf = np.empty(RL_K)
    for s in range(T + 1):
        n = 0
        k = s - 1
        while k >= 0 and k >= s - RL_W and n < RL_K:
            if tr[k]:
                buf[n] = x[k]
                n += 1
            k -= 1
        if n > 0:
            out[0, s] = np.median(buf[:n])
        n = 0
        k = s
        while k < T and k < s + RL_W and n < RL_K:
            if tr[k]:
                buf[n] = x[k]
                n += 1
            k += 1
        if n > 0:
            out[1, s] = np.median(buf[:n])
    return out


@njit(cache=True)
def _returns_rl(gs, ge, x, xo, rl):

    if rl.shape[0] == 0:
        return _returns(gs, ge, x, xo)
    left = rl[0, gs]
    right = rl[1, ge]
    hl = np.isfinite(left)
    hr = np.isfinite(right)
    if not hl and not hr:
        return _returns(gs, ge, x, xo)
    if not hl:
        left = right
    if not hr:
        right = left
    S = 0.0
    nn = 0
    for k in range(gs, ge):
        if xo[k]:
            S += x[k]
            nn += 1
    if nn == 0:
        return False
    return abs(right - left) < 0.5 * abs(S / nn - 0.5 * (left + right))


@njit(cache=True)
def _disc_d(Szs, Sis, cset):
    """offset d in cset minimising sum (zb - d/s)^2 = Sbb - 2 d Szs + d^2 Sis (convex: a neighbour of Szs / Sis)"""
    mu = Szs / Sis
    lo = 0
    hi = cset.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if cset[mid] < mu:
            lo = mid + 1
        else:
            hi = mid
    best = np.inf
    bd = 0.0
    for k in range(lo - 1, lo + 1):
        if k >= 0 and k < cset.shape[0]:
            d = cset[k]
            v = -2.0 * d * Szs + d * d * Sis
            if v < best:
                best = v
                bd = d
    return bd, best


@njit(cache=True)
def _cost(m, s, e, Pf, Pi, SL, nxt, cset, x, xo, a, rl):
    """cost (nats) of type m on local cells [s, e)"""
    nb = Pi[e, 0] - Pi[s, 0]
    nl = Pi[e, 3] - Pi[s, 3]
    if nb == 0 and nl == 0:
        return 0.0
    Sbb = Pf[e, 1] - Pf[s, 1]
    Sll = Pf[e, 4] - Pf[s, 4]
    if m == 0:
        return 0.5 * (Sbb + Sll)
    if m == 7:  # STUCK
        f = nxt[s]
        if f >= e:
            return 0.0
        return 0.0 if Pi[e, 4] - Pi[f + 1, 4] == 0 else np.inf
    if m == 1:  # SPIKE (loc model)
        if not _returns_rl(a + s, a + e, x, xo, rl):
            return np.inf
        res = 0.0
        if nl > 0:
            Sl = Pf[e, 3] - Pf[s, 3]
            res = Sll - Sl * Sl / nl
            if res < 0.0:
                res = 0.0
        return 0.5 * res + 0.5 * Sbb
    if m == 5:  # NOISE (loc model)
        res = 0.5 * Sll
        if nl > 0:
            v = Sll / nl
            if v > 1.0:
                res = 0.5 * nl * (1.0 + math.log(v))
        return res + 0.5 * Sbb
    # blk models
    Sb = Pf[e, 0] - Pf[s, 0]
    if m == 2:  # LEVEL
        if nb == 0:
            res = 0.0
        elif cset.shape[0] == 0:
            res = Sbb - Sb * Sb / nb
        else:
            Sis = Pf[e, 8] - Pf[s, 8]
            if Sis > 0.0:
                _d, best = _disc_d(Pf[e, 7] - Pf[s, 7], Sis, cset)
                res = Sbb + best
            else:
                res = Sbb
    elif m == 3:  # RAMP
        res = Sbb
        if nb > 0:
            dS1 = Pi[e, 1] - Pi[s, 1]
            dS2 = Pi[e, 2] - Pi[s, 2]
            S1 = dS1 - s * nb
            S2 = dS2 - 2 * s * dS1 + s * s * nb
            fS1 = float(S1)
            Sty = (Pf[e, 2] - Pf[s, 2]) - s * Sb
            Sxx = float(S2) - fS1 * fS1 / nb
            Sxy = Sty - fS1 * Sb / nb
            res = Sbb - Sb * Sb / nb
            if Sxx > 1e-9:
                res -= Sxy * Sxy / Sxx
    elif m == 4:  # GAIN
        Shh = Pf[e, 5] - Pf[s, 5]
        Suh = Pf[e, 6] - Pf[s, 6]
        res = Sbb
        if Shh > 1e-300:
            res -= Suh * Suh / Shh
    elif m == 6:  # STRUCT
        if nb > 0:
            v = Sbb / nb
            if v > 1.0:
                return 0.5 * nb * (1.0 + math.log(v)) + 0.5 * Sll
        res = Sbb
    else:  # SHIFT
        res = np.inf
        for j in range(SL.shape[1]):
            dd = SL[e, j] - SL[s, j]
            if dd < res:
                res = dd
        if nb == 0:
            res = 0.0
    if res < 0.0:
        res = 0.0
    return 0.5 * res + 0.5 * Sll


@njit(cache=True)
def _dp(n, Pf, Pi, SL, nxt, cset, x, xo, a, allowed, betas, minlen, maxlen, prune, rl):
    """PELT (prune=True) or the same candidate scan without pruning; returns F, back_s, back_m"""
    F = np.empty(n + 1)
    F[0] = 0.0
    bs = np.empty(n + 1, np.int64)
    bm = np.empty(n + 1, np.int64)
    cap = min(n, maxlen) + 2
    cs = np.empty((NT, cap), np.int64)
    cx = np.empty((NT, cap), np.int64)
    cv = np.empty((NT, cap))
    cnt = np.zeros(NT, np.int64)
    for t in range(1, n + 1):
        best = F[t - 1] + _cost(0, t - 1, t, Pf, Pi, SL, nxt, cset, x, xo, a, rl)
        bsel = t - 1
        msel = 0
        for m in range(1, NT):
            if not allowed[m]:
                continue
            bt = betas[m]
            if m == 1:
                for s in range(max(0, t - SPIKE_MAX), t):
                    lb = F[s] + bt
                    if lb >= best:
                        continue
                    cspk = _cost(1, s, t, Pf, Pi, SL, nxt, cset, x, xo, a, rl)
                    if betas.shape[0] > NT and betas[NT] > 0.0 and cspk < np.inf:
                        cspk = 0.0
                    v = lb + cspk
                    if v < best:
                        best = v
                        bsel = s
                        msel = 1
                continue
            sn = t - minlen[m]
            if sn >= 0 and t - sn <= maxlen:
                cs[m, cnt[m]] = sn
                cx[m, cnt[m]] = _BIG
                cnt[m] += 1
            for k in range(cnt[m]):
                s = cs[m, k]
                lb = F[s] + bt
                if lb >= best:  # cost >= 0: cannot be strictly better; lower bound kept for pruning
                    cv[m, k] = lb
                    continue
                v = lb + _cost(m, s, t, Pf, Pi, SL, nxt, cset, x, xo, a, rl)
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
        for m in range(2, NT):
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
def _full_dp(n, Pf, Pi, SL, nxt, cset, x, xo, a, allowed, betas, minlen, maxlen, rl):
    """reference optimal partitioning: no pruning, no bounds"""
    F = np.empty(n + 1)
    F[0] = 0.0
    bs = np.empty(n + 1, np.int64)
    bm = np.empty(n + 1, np.int64)
    for t in range(1, n + 1):
        best = F[t - 1] + _cost(0, t - 1, t, Pf, Pi, SL, nxt, cset, x, xo, a, rl)
        bsel = t - 1
        msel = 0
        for m in range(1, NT):
            if not allowed[m]:
                continue
            lo = max(0, t - (SPIKE_MAX if m == 1 else maxlen))
            for s in range(lo, t - minlen[m] + 1):
                cspk = _cost(m, s, t, Pf, Pi, SL, nxt, cset, x, xo, a, rl)
                if m == 1 and betas.shape[0] > NT and betas[NT] > 0.0 and cspk < np.inf:
                    cspk = 0.0
                v = F[s] + betas[m] + cspk
                if v < best:
                    best = v
                    bsel = s
                    msel = m
        F[t] = best
        bs[t] = bsel
        bm[t] = msel
    return F, bs, bm


@njit(cache=True)
def _seg_stats(m, s, e, a, Pf, Pi, SL, cset, x, xo, g, okb, sb, rho, lags, out):
    """Z_j and writeback parameters of a type-m segment on local cells [s, e) (see module doc)"""
    for k in range(_NS):
        out[k] = np.nan
    rb = 0.0
    for t in range(a + s, a + e):
        rb += rho[t]
    rb /= e - s
    if rb < 0.0:
        rb = 0.0
    if rb > 0.98:
        rb = 0.98
    fac = (1.0 - rb) / (1.0 + rb)
    out[S_RHO] = rb
    nb = Pi[e, 0] - Pi[s, 0]
    nl = Pi[e, 3] - Pi[s, 3]
    Sb = Pf[e, 0] - Pf[s, 0]
    Sbb = Pf[e, 1] - Pf[s, 1]
    Sl = Pf[e, 3] - Pf[s, 3]
    Sll = Pf[e, 4] - Pf[s, 4]
    if m == 1 or m == 5:
        n = nl
    elif m == 7:
        n = 0
        for t in range(a + s, a + e):
            if xo[t]:
                n += 1
    else:
        n = nb
    out[S_N] = n
    Leff = n * fac
    out[S_LEFF] = Leff
    if m == 2:  # LEVEL
        out[S_Z] = Sb / nb * math.sqrt(Leff) if nb > 0 else 0.0
        if cset.shape[0] > 0:
            Sis = Pf[e, 8] - Pf[s, 8]
            out[S_MU] = _disc_d(Pf[e, 7] - Pf[s, 7], Sis, cset)[0] if Sis > 0.0 else 0.0
        elif nb > 0:
            r = np.empty(nb)
            k = 0
            for t in range(a + s, a + e):
                if okb[t]:
                    r[k] = x[t] - g[t]
                    k += 1
            r = np.sort(r)
            cut = int(0.1 * nb)
            acc = 0.0
            for k in range(cut, nb - cut):
                acc += r[k]
            out[S_MU] = acc / (nb - 2 * cut)
        out[S_AZ] = Sb / nb if nb > 0 else 0.0
    elif m == 1:  # SPIKE
        out[S_Z] = Sl / math.sqrt(nl) if nl > 0 else 0.0
        out[S_AZ] = Sl / nl if nl > 0 else 0.0
    elif m == 3:  # RAMP
        out[S_Z] = Sb / nb * math.sqrt(Leff) if nb > 0 else 0.0
        if nb >= 2:
            dS1 = Pi[e, 1] - Pi[s, 1]
            dS2 = Pi[e, 2] - Pi[s, 2]
            S1 = float(dS1 - s * nb)
            S2 = float(dS2 - 2 * s * dS1 + s * s * nb)
            Sty = (Pf[e, 2] - Pf[s, 2]) - s * Sb
            Sxx = S2 - S1 * S1 / nb
            Sxy = Sty - S1 * Sb / nb
            if Sxx > 1e-9:
                bz = Sxy / Sxx
                az = (Sb - bz * S1) / nb
                tend = float(e - 1 - s)
                yend = az + bz * tend
                var = (1.0 / nb + (tend - S1 / nb) ** 2 / Sxx) / fac
                out[S_Z] = yend / math.sqrt(var)
                out[S_AZ] = az
                out[S_BZ] = bz
        # writeback parameters: OLS of r_blk = x - g on (t - s), scaled units
        n0 = 0
        st = 0.0
        sr = 0.0
        stt = 0.0
        str_ = 0.0
        for t in range(a + s, a + e):
            if okb[t]:
                tt = float(t - a - s)
                rr = x[t] - g[t]
                n0 += 1
                st += tt
                sr += rr
                stt += tt * tt
                str_ += tt * rr
        if n0 > 0:
            dxx = stt - st * st / n0
            if n0 >= 2 and dxx > 1e-9:
                bb = (str_ - st * sr / n0) / dxx
            else:
                bb = 0.0
            out[S_A] = (sr - bb * st) / n0
            out[S_B] = bb
    elif m == 4:  # GAIN
        Shh = Pf[e, 5] - Pf[s, 5]
        Suh = Pf[e, 6] - Pf[s, 6]
        if Shh > 1e-300 and nb > 0:
            out[S_A] = Suh / Shh
            out[S_Z] = Suh / math.sqrt(Shh) * math.sqrt(fac)
        else:
            out[S_A] = 0.0
            out[S_Z] = 0.0
    elif m == 5:  # NOISE
        if nl > 0:
            v = max(Sll / nl, 1e-300)
            out[S_V] = v
            out[S_Z] = math.log(v) / math.sqrt(2.0 / nl)
        else:
            out[S_Z] = 0.0
    elif m == 6:  # STRUCT
        if nb > 0:
            v = max(Sbb / nb, 1e-300)
            out[S_V] = v
            out[S_Z] = math.log(v) / math.sqrt(2.0 / max(Leff, 1e-12))
        else:
            out[S_Z] = 0.0
    elif m == 7:  # STUCK
        out[S_Z] = np.inf
        for t in range(a + s, a + e):
            if xo[t]:
                out[S_V] = x[t]
                break
    else:  # SHIFT
        best = np.inf
        bj = 0
        for j in range(SL.shape[1]):
            dd = SL[e, j] - SL[s, j]
            if dd < best:
                best = dd
                bj = j
        out[S_LAG] = lags[bj]
        dC = 0.5 * (Sbb - best) if nb > 0 else 0.0
        out[S_Z] = math.sqrt(2.0 * dC) if dC > 0.0 else 0.0


@njit(cache=True)
def _backtrack(n, bs, bm):
    ss = np.empty(n, np.int64)
    ee = np.empty(n, np.int64)
    mm = np.empty(n, np.int64)
    k = 0
    t = n
    while t > 0:
        s = bs[t]
        m = bm[t]
        if m != 0:
            ss[k] = s
            ee[k] = t
            mm[k] = m
            k += 1
        t = s
    o = np.arange(k - 1, -1, -1)
    return ss[o], ee[o], mm[o]


@njit(cache=True)
def _one_region(
    a, b, x, xo, g, zb, okb, zl, okl, sb, rho, hc, allowed, cset, betas, minlen, maxlen, lags, mode, rl
):
    """mode 0: PELT, 1: same scan without pruning, 2: reference full DP. -> (s, e global), types, stats (k, _NS), F(n)"""
    do_shift = allowed[8]
    Pf, Pi, SL, nxt = _build(a, b, x, xo, g, zb, okb, zl, okl, sb, hc, lags, do_shift)
    n = b - a
    if mode == 2:
        F, bs, bm = _full_dp(n, Pf, Pi, SL, nxt, cset, x, xo, a, allowed, betas, minlen, maxlen, rl)
    else:
        F, bs, bm = _dp(
            n, Pf, Pi, SL, nxt, cset, x, xo, a, allowed, betas, minlen, maxlen, mode == 0, rl
        )
    ss, ee, mm = _backtrack(n, bs, bm)
    st = np.empty((ss.shape[0], _NS))
    for j in range(ss.shape[0]):
        _seg_stats(mm[j], ss[j], ee[j], a, Pf, Pi, SL, cset, x, xo, g, okb, sb, rho, lags, st[j])
    return ss + a, ee + a, mm, st, F[n]


@njit(cache=True, parallel=True)
def _run_regions(
    ta,
    tb,
    x,
    xo,
    g,
    zb,
    okb,
    zl,
    okl,
    sb,
    rho,
    hc,
    allowed,
    cset,
    betas,
    minlen,
    maxlen,
    lags,
    out_end,
    out_type,
    out_st,
    rl,
):
    """all regions of one channel in parallel; writes at each non-clean segment start: end, type, stats"""
    for k in prange(ta.shape[0]):
        ss, ee, mm, st, _ = _one_region(
            ta[k],
            tb[k],
            x,
            xo,
            g,
            zb,
            okb,
            zl,
            okl,
            sb,
            rho,
            hc,
            allowed,
            cset,
            betas,
            minlen,
            maxlen,
            lags,
            0,
            rl,
        )
        for j in range(ss.shape[0]):
            out_end[ss[j]] = ee[j]
            out_type[ss[j]] = mm[j]
            for q in range(_NS):
                out_st[ss[j], q] = st[j, q]


@njit(cache=True)
def _zero_grad_runs(x, xo, min_len):
    """C1 runs: maximal runs of zero first differences between consecutive observed cells, >= min_len cells
    -> (starts, ends_excl)"""
    T = x.shape[0]
    st = np.empty(T, np.int64)
    en = np.empty(T, np.int64)
    k = 0
    i = 1
    while i < T:
        if xo[i] and xo[i - 1] and x[i] == x[i - 1]:
            j = i + 1
            while j < T and xo[j] and xo[j - 1] and x[j] == x[j - 1]:
                j += 1
            if j - i + 1 >= min_len:
                st[k] = i - 1
                en[k] = j
                k += 1
            i = j
        else:
            i += 1
    return st[:k].copy(), en[:k].copy()


# ------------------------------------------------------------------------------------------------------ set-up
def stair_mode_of(mode):
    return mode if mode is not None else ("A" if STAIR_RULE else "generic")


def allowed_types(ctype, stair=False, levels=None, mode=None):

    ct = int(ctype)
    names = set(ALLOWED.get(ct, ALLOWED[CONT]))
    if ct != CONT and not (ct == DISC and DISC_STUCK):
        names.discard("stuck")
    md = stair_mode_of(mode)
    if stair and md in ("A", "AB"):
        names = {"level"}
    elif stair and md == "B":
        names = {"level", "stuck", "struct"}
    elif stair:
        names -= {"stuck", "noise"}
    if ct == DISC and levels is not None and np.unique(np.asarray(levels, np.float64)).size < 2:
        names.discard("level")  # no other level to move to
    al = np.zeros(NT, np.bool_)
    for nm in names:
        al[TYPE_ID[nm]] = True
    return al


PEN_HALF = False


def penalties(T_total):

    b = 2.0 * (1.0 + PM) * math.log(max(float(T_total), 2.0))
    if PEN_HALF:
        for nm in ("level", "ramp", "gain"):
            b[TYPE_ID[nm]] *= 0.5
    b[CLEAN] = 0.0
    return np.ascontiguousarray(b)


def level_diffs(levels):
    """sorted unique nonzero differences between DISC levels (scaled units)"""
    if levels is None:
        return np.zeros(0)
    lv = np.unique(np.asarray(levels, np.float64))
    if lv.size < 2:
        return np.zeros(0)
    d = (lv[:, None] - lv[None, :]).ravel()
    return np.ascontiguousarray(np.unique(d[d != 0]))


def channel_arrays(x, g_blk, z_blk, z_loc, s_blk, rho, obs):
    """contiguous 1-D arrays of one channel for the numba core: x (0 at unobserved), xo, g, zb, okb, zl, okl, sb, rho"""
    x = np.asarray(x, np.float64)
    xo = np.asarray(obs, bool) & np.isfinite(x)
    g = np.asarray(g_blk, np.float64)
    sb = np.asarray(s_blk, np.float64)
    sbok = np.isfinite(sb) & (sb > 0)
    zb = np.asarray(z_blk, np.float64)
    zl = np.asarray(z_loc, np.float64)
    okb = xo & np.isfinite(zb) & np.isfinite(g) & sbok
    okl = xo & np.isfinite(zl)
    rh = np.asarray(rho, np.float64)
    rh = np.clip(np.where(np.isfinite(rh), rh, 0.0), 0.0, 0.98)
    c = np.ascontiguousarray
    return (
        c(np.where(xo, x, 0.0)),
        c(xo),
        c(np.where(np.isfinite(g), g, np.nan)),
        c(np.where(okb, zb, 0.0)),
        c(okb),
        c(np.where(okl, zl, 0.0)),
        c(okl),
        c(np.where(sbok, sb, 1.0)),
        c(rh),
    )


def _prep(x, g_blk, z_blk, z_loc, s_blk, rho, obs, ctype, stair, med, q, levels, T_total):
    arrs = channel_arrays(x, g_blk, z_blk, z_loc, s_blk, rho, obs)
    al = allowed_types(ctype, stair, levels)
    cset = level_diffs(levels) if int(ctype) == DISC else np.zeros(0)
    return arrs, float(med) / float(q), al, cset, penalties(T_total)


# ------------------------------------------------------------------------------------------- public: test hooks
def segment_region(
    x,
    g_blk,
    z_blk,
    z_loc,
    s_blk,
    rho,
    obs,
    ctype=CONT,
    stair=False,
    med=0.0,
    q=1.0,
    levels=None,
    T_total=None,
    s0=0,
    e0=None,
    mode=0,
    maxlen=MAXLEN,
):
    """C5 on region [s0, e0) of one channel (1-D scaled arrays). mode 0 PELT, 2 reference full DP.
    Returns (list of (s, e, type_name, Z), F_n)."""
    T = len(x)
    e0 = T if e0 is None else e0
    arrs, hc, al, cset, betas = _prep(
        x,
        g_blk,
        z_blk,
        z_loc,
        s_blk,
        rho,
        obs,
        ctype,
        stair,
        med,
        q,
        levels,
        T if T_total is None else T_total,
    )
    ss, ee, mm, st, Fn = _one_region(
        int(s0), int(e0), *arrs, hc, al, cset, betas, MINLEN, int(maxlen), LAGS, int(mode), _NORL
    )
    return [
        (int(a), int(b), TYPE_NAMES[int(m)], float(z)) for a, b, m, z in zip(ss, ee, mm, st[:, S_Z])
    ], float(Fn)


def full_dp(
    x,
    g_blk,
    z_blk,
    z_loc,
    s_blk,
    rho,
    obs,
    ctype=CONT,
    stair=False,
    med=0.0,
    q=1.0,
    levels=None,
    T_total=None,
    s0=0,
    e0=None,
    maxlen=MAXLEN,
):
    """reference optimal partitioning (no pruning) on [s0, e0); same return as segment_region"""
    return segment_region(
        x, g_blk, z_blk, z_loc, s_blk, rho, obs, ctype, stair, med, q, levels, T_total, s0, e0, 2, maxlen
    )


def segment_costs(
    x, g_blk, z_blk, z_loc, s_blk, obs, s, e, a=0, b=None, med=0.0, q=1.0, ctype=CONT, levels=None
):
    """all type costs (nats) of global cells [s, e) inside region [a, b) (test hook; ignores channel-type rules)"""
    T = len(x)
    b = T if b is None else b
    arrs = channel_arrays(x, g_blk, z_blk, z_loc, s_blk, np.zeros(T), obs)
    xx, xo, g, zb, okb, zl, okl, sb, _ = arrs
    cset = level_diffs(levels) if int(ctype) == DISC else np.zeros(0)
    Pf, Pi, SL, nxt = _build(a, b, xx, xo, g, zb, okb, zl, okl, sb, float(med) / float(q), LAGS, True)
    return {
        TYPE_NAMES[m]: float(_cost(m, s - a, e - a, Pf, Pi, SL, nxt, cset, xx, xo, a, _NORL))
        for m in range(NT)
    }


def segment_stats(
    x,
    g_blk,
    z_blk,
    z_loc,
    s_blk,
    rho,
    obs,
    m,
    s,
    e,
    a=0,
    b=None,
    med=0.0,
    q=1.0,
    ctype=CONT,
    levels=None,
):
    """(test hook) stats row of a type-m segment [s, e) inside region [a, b): dict column -> value"""
    T = len(x)
    b = T if b is None else b
    xx, xo, g, zb, okb, zl, okl, sb, rh = channel_arrays(x, g_blk, z_blk, z_loc, s_blk, rho, obs)
    cset = level_diffs(levels) if int(ctype) == DISC else np.zeros(0)
    Pf, Pi, SL, nxt = _build(a, b, xx, xo, g, zb, okb, zl, okl, sb, float(med) / float(q), LAGS, True)
    out = np.empty(_NS)
    m = TYPE_ID[m] if isinstance(m, str) else int(m)
    _seg_stats(m, s - a, e - a, a, Pf, Pi, SL, cset, xx, xo, g, okb, sb, rh, LAGS, out)
    return dict(zip(("Z", "mu", "a", "b", "v", "lag", "n", "rho", "L_eff", "a_z", "b_z"), out.tolist()))


def zero_grad_runs(x, obs, min_len=STUCK_MIN):
    """1-D: C1 zero-gradient runs (>= min_len cells) -> list of (s, e_excl)"""
    x = np.asarray(x, np.float64)
    xo = np.asarray(obs, bool) & np.isfinite(x)
    st, en = _zero_grad_runs(
        np.ascontiguousarray(np.where(xo, x, 0.0)), np.ascontiguousarray(xo), int(min_len)
    )
    return list(zip(st.tolist(), en.tolist()))


# ------------------------------------------------------------------------------------------------- public: ctx
def _params(m, st_row, s, e, c, med, q, extra):
    p = {
        "L": int(e - s),
        "n_obs": int(st_row[S_N]),
        "rho": float(st_row[S_RHO]),
        "L_eff": float(st_row[S_LEFF]),
    }
    if m == LEVEL:
        p["mu"] = float(st_row[S_MU])  # scaled units (r_blk = x - g_blk), writeback x - mu
        p["mu_raw"] = float(st_row[S_MU]) * q
        p["mu_z"] = float(st_row[S_AZ])
    elif m == SPIKE:
        p["mu_z"] = float(st_row[S_AZ])
    elif m == RAMP:
        p["a"], p["b"] = float(st_row[S_A]), float(st_row[S_B])  # r_blk ~ a + b (t - s), scaled units
        p["a_raw"], p["b_raw"] = float(st_row[S_A]) * q, float(st_row[S_B]) * q
        p["a_z"], p["b_z"] = float(st_row[S_AZ]), float(st_row[S_BZ])
    elif m == GAIN:
        p["a"] = float(st_row[S_A])  # raw units: x_raw ~ (1 + a) g_raw, writeback x_raw / (1 + a)
    elif m in (NOISE, STRUCT):
        p["v"] = float(st_row[S_V])  # variance ratio on z (mean z^2)
    elif m == STUCK:
        p["v_scaled"] = float(st_row[S_V])
        p["v"] = float(st_row[S_V]) * q + med  # raw stuck value
    elif m == SHIFT:
        p["lag"] = int(st_row[S_LAG])  # x_t ~ g_blk[t - lag]; writeback x_{t + lag}
    p.update(extra)
    return p


def _level_like_z(zb, okb, rh, s0, e0):

    m = okb[s0:e0]
    n = int(m.sum())
    rb = float(rh[s0:e0].mean()) if e0 > s0 else 0.0
    Le = n * (1 - rb) / (1 + rb)
    if n == 0:
        return 0.0, 0, rb, 0.0
    return float(np.mean(zb[s0:e0][m]) * math.sqrt(max(Le, 0.0))), n, rb, Le


def _runs_of(mask):
    """(starts, ends_exclusive) of the True runs of a 1-D bool array"""
    d = np.diff(np.r_[0, np.asarray(mask, np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _split_at(ta, tb, cuts):
    """split runs [ta, tb) at the sorted cut positions"""
    if cuts is None or len(cuts) == 0 or len(ta) == 0:
        return ta, tb
    oa, ob = [], []
    for a, b in zip(ta.tolist(), tb.tolist()):
        i = int(np.searchsorted(cuts, a, side="right"))
        while i < len(cuts) and cuts[i] < b:
            oa.append(a)
            ob.append(int(cuts[i]))
            a = int(cuts[i])
            i += 1
        oa.append(a)
        ob.append(b)
    return np.asarray(oa, np.int64), np.asarray(ob, np.int64)


def segment_all(
    ctx,
    x,
    g_blk,
    g_loc,
    z_blk,
    z_loc,
    s_blk,
    s_loc,
    rho,
    cand,
    stair,
    channels=None,
    forced_stuck=True,
    maxlen=MAXLEN,
    T_total=None,
    split_folds=False,
    stair_mode=None,
    drop_types=(),
    snap_stuck=False,
    spike_both=False,
    trust=None,
):
    """V25 2.4 + 2.5.1 on every channel. x, g_blk, g_loc: (T,C) scaled (x NaN at missing; x may be the peeled series);
    z_blk, z_loc: (T,C) standardised residuals (NaN at unobserved); s_blk, s_loc: (T,C) local scales (scaled units);
    rho: (T,C) flank rho; cand: (T,C) bool candidate mask (C4); stair: (C,) bool.
    g_loc and s_loc are accepted for interface symmetry (the costs use z_loc only).
    Returns the non-clean segments, sorted by (c, s): Seg2(c, s, e, type, params, Z) with params
      L (= e - s), n_obs (counted cells of the type's residual), rho (mean flank rho), L_eff, stair, ctype, fold (start
      cell, if ctx.fold) and per type: level mu / mu_raw / mu_z (DISC: the chosen level difference), spike mu_z,
      ramp a, b (scaled, r_blk ~ a + b (t - s)) / a_raw, b_raw / a_z, b_z, gain a (raw units), noise / struct v,
      stuck v (raw) / v_scaled / forced, shift lag.
    split_folds=True (round-1 cross-fit): no segment crosses a change of ctx.fold (each fold block is its own series).
    V38: stair_mode may be a per-channel sequence (length C; the mode of channel c, staircase channels only); trust =
    optional (T,C) bool (pi >= 0.5): the spike return rule uses the robust two-sided levels (T3, _returns_rl).
    """
    T, C = ctx.T, ctx.C
    betas = penalties(T if T_total is None else T_total)
    if spike_both:
        betas = np.ascontiguousarray(np.r_[betas, 1.0])
    x = np.asarray(x, np.float64)
    obs = np.asarray(ctx.obs, bool) & np.isfinite(x)
    stair = np.zeros(C, bool) if stair is None else np.asarray(stair, bool)
    cand = np.asarray(cand, bool)
    out_end = np.empty(T, np.int64)
    out_type = np.zeros(T, np.int64)
    out_st = np.empty((T, _NS))
    cuts = None
    if split_folds and ctx.fold is not None:
        cuts = (np.flatnonzero(np.diff(np.asarray(ctx.fold)) != 0) + 1).astype(np.int64)
    segs = []
    for c in range(C) if channels is None else channels:
        ct = int(ctx.ctype[c]) if ctx.ctype is not None else CONT
        st_c = bool(stair[c])
        lv = ctx.levels[c] if (ctx.levels is not None and ct == DISC) else None
        med, q = float(ctx.med[c]), float(ctx.q[c])
        md = stair_mode_of(stair_mode[c] if isinstance(stair_mode, (list, tuple)) else stair_mode)
        al = allowed_types(ct, st_c, lv, md)
        plain = not st_c and ct != DISC
        if plain and drop_types:
            for nm in drop_types:
                if nm in TYPE_ID:
                    al[TYPE_ID[nm]] = False
        zb_stuck = None
        if snap_stuck and (st_c or ct == DISC):
            from ..part_a.channels import plateau_values

            pv = (
                np.asarray(lv, np.float64)
                if (ct == DISC and lv is not None and len(lv))
                else plateau_values(x[:, c], obs[:, c])
            )
            if len(pv):
                gcol = np.asarray(g_blk[:, c], np.float64)
                gs = pv[np.abs(np.nan_to_num(gcol)[:, None] - pv[None, :]).argmin(1)]
                with np.errstate(invalid="ignore", divide="ignore"):
                    zb_stuck = np.where(
                        obs[:, c],
                        (np.nan_to_num(x[:, c]) - gs) / np.asarray(s_blk[:, c], np.float64),
                        np.nan,
                    )
        cset = level_diffs(lv) if ct == DISC else np.zeros(0)
        arrs = channel_arrays(
            x[:, c], g_blk[:, c], z_blk[:, c], z_loc[:, c], s_blk[:, c], rho[:, c], obs[:, c]
        )
        xx, xo = arrs[0], arrs[1]
        reg = cand[:, c].copy()
        extra = {"stair": st_c, "ctype": ct}
        if st_c and md == "B":
            extra["snapB"] = True
        if forced_stuck and ct == CONT and not st_c and "stuck" not in (drop_types or ()):
            fs, fe = _zero_grad_runs(xx, xo, STUCK_MIN)
            rh = arrs[8]
            fs, fe = _split_at(fs, fe, cuts)
            for a, b in zip(fs.tolist(), fe.tolist()):
                reg[a:b] = False
                if b - a < STUCK_MIN:
                    continue  # piece of a run cut by a fold boundary
                nck = -(-(b - a) // maxlen)  # even chunks <= maxlen (none shorter than 8)
                bounds = [a + ((b - a) * i) // nck for i in range(nck + 1)]
                for s0, e0 in zip(bounds[:-1], bounds[1:]):
                    v = float(xx[s0:e0][xo[s0:e0]][0])
                    Zs, n, rb, Le = _level_like_z(arrs[3], arrs[4], rh, s0, e0)
                    p = {
                        "L": e0 - s0,
                        "n_obs": n,
                        "rho": rb,
                        "L_eff": Le,
                        "v_scaled": v,
                        "v": v * q + med,
                        "forced": True,
                        **extra,
                    }
                    if ctx.fold is not None:
                        p["fold"] = int(ctx.fold[s0])
                    segs.append(Seg2(int(c), int(s0), int(e0), "stuck", p, Zs))
        if ct == DISC and lv is not None and len(lv):
            from ..part_a.channels import near_levels, plateau_tol

            off = xo & ~near_levels(xx, lv, plateau_tol(lv))
            if off.any():
                rh = arrs[8]
                fs, fe = _split_at(*_runs_of(off), cuts)
                for a, b in zip(fs.tolist(), fe.tolist()):
                    reg[a:b] = False
                    nck = -(-(b - a) // maxlen)
                    bounds = [a + ((b - a) * i) // nck for i in range(nck + 1)]
                    for s0, e0 in zip(bounds[:-1], bounds[1:]):
                        n = int(xo[s0:e0].sum())
                        rb = float(rh[s0:e0].mean())
                        p = {
                            "L": e0 - s0,
                            "n_obs": n,
                            "rho": rb,
                            "L_eff": n * (1 - rb) / (1 + rb),
                            "forced": True,
                            "levels": [float(v) for v in lv],
                            **extra,
                        }
                        if ctx.fold is not None:
                            p["fold"] = int(ctx.fold[s0])
                        segs.append(Seg2(int(c), int(s0), int(e0), "offlevel", p, float("inf")))
        if not al[1:].any():
            continue
        ta, tb = _split_at(*regions_of(reg), cuts)
        if len(ta) == 0:
            continue
        out_end[:] = -1
        sr = (st_c and md in ("A", "AB")) or (
            ct == DISC and lv is not None and len(lv) > 0
        )  # spec (6): DISC uses the stair rule too
        ml = MINLEN.copy()
        if sr:
            ml[LEVEL] = 1
            qz = (
                float(np.min(np.diff(np.asarray(lv, np.float64))))
                if (ct == DISC and len(lv) > 1)
                else (0.0 if ct == DISC else stair_quantum(xx, xo))
            )
        rl = (
            _robust_levels(xx, np.ascontiguousarray(xo & np.asarray(trust[:, c], bool)))
            if (trust is not None and al[SPIKE])
            else _NORL
        )
        _run_regions(
            ta, tb, *arrs, med / q, al, cset, betas, ml, int(maxlen), LAGS, out_end, out_type, out_st, rl
        )
        for s0 in np.flatnonzero(out_end >= 0):
            e0 = int(out_end[s0])
            m = int(out_type[s0])
            ex = dict(extra)
            if sr and m == LEVEL:
                ok_r, pre, post = stair_return(xx, xo, int(s0), e0, qz)
                if not ok_r:
                    continue
                pl = 0.5 * (pre + post)
                ex.update(pre=pre, post=post, plateau=pl, plateau_raw=pl * q + med, quantum=qz)
            if ctx.fold is not None:
                ex["fold"] = int(ctx.fold[s0])
            if m == STUCK:
                ex["forced"] = False
                if zb_stuck is not None:
                    okz = arrs[1] & np.isfinite(zb_stuck)
                    Zs, n, rb, Le = _level_like_z(np.nan_to_num(zb_stuck), okz, arrs[8], int(s0), e0)
                    ex["snap_stuck"] = True
                else:
                    Zs, n, rb, Le = _level_like_z(arrs[3], arrs[4], arrs[8], int(s0), e0)
                pr = _params(m, out_st[s0], s0, e0, c, med, q, ex)
                pr.update(n_obs=n, rho=rb, L_eff=Le)
                segs.append(Seg2(int(c), int(s0), e0, "stuck", pr, Zs))
                continue
            segs.append(
                Seg2(
                    int(c),
                    int(s0),
                    e0,
                    TYPE_NAMES[m],
                    _params(m, out_st[s0], s0, e0, c, med, q, ex),
                    float(out_st[s0, S_Z]),
                )
            )
    segs.sort(key=lambda sg: (sg.c, sg.s))
    return segs


def stair_quantum(xx, xo, tol=1e-6, frac=0.9):
    """quantised step of a staircase channel (scaled units), 0 if none: the smallest nonzero |first difference| between
    consecutive observed cells, when >= 90 % of the nonzero |differences| are integer multiples of it (relative tol 1e-6)
    """
    ok = xo[1:] & xo[:-1]
    d = np.abs(np.diff(xx))[ok]
    d = d[d > 0]
    if d.size == 0:
        return 0.0
    q0 = float(d.min())
    r = d / q0
    return q0 if np.mean(np.abs(r - np.round(r)) <= tol * np.maximum(1.0, r)) >= frac else 0.0


def _plateau(xx, xo, edge, step):

    T = xx.shape[0]
    k, n = edge, 0
    while 0 <= k < T and n < RET_SEARCH and not xo[k]:
        k += step
        n += 1
    if not (0 <= k < T) or not xo[k]:
        return None
    vals = [float(xx[k])]
    j, walked = k + step, 1
    while 0 <= j < T and walked < PLATEAU_MAX:
        if xo[j]:
            if xx[j] != vals[-1]:
                break
            vals.append(float(xx[j]))
        j += step
        walked += 1
    return float(np.median(vals))


def stair_return(xx, xo, s, e, quantum):

    pre, post = _plateau(xx, xo, s - 1, -1), _plateau(xx, xo, e, 1)
    if pre is None and post is None:
        return False, np.nan, np.nan
    pre = post if pre is None else pre
    post = pre if post is None else post
    seg = xx[s:e][xo[s:e]]
    if seg.size == 0:
        return False, pre, post
    D = float(np.mean(np.abs(seg - 0.5 * (pre + post))))
    same = abs(post - pre) < 0.5 * D or (quantum > 0 and abs(post - pre) <= quantum * (1 + 1e-6))
    differs = min(float(np.mean(np.abs(seg - pre))), float(np.mean(np.abs(seg - post)))) > 0
    return bool(same and differs), pre, post


def segs_to_mask(segs, T, C, obs=None):
    """(T,C) bool mask of the cells covered by segs (restricted to obs if given)"""
    M = np.zeros((T, C), bool)
    for sg in segs:
        M[sg.s : sg.e, sg.c] = True
    return M & obs if obs is not None else M
