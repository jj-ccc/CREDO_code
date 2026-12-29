"""CREDO A3 (and A7 later): Efron local false discovery rate, initial clean weights pi, absolute-clean cells, candidate
suspicious segments (spec 'A3 π 的初值：局部假发现率').

local_fdr(values, null_values=None, center_frac=0.8, one_sided=True, return_info=False) -> lfdr (same shape, [0, 1])
  atom: if >= 1% of the values equal the minimum (u = max of z-scores has a point mass at its floor, because the stuck /
       cross probes are exactly 0 on most cells), those cells get lfdr = 1 and the densities below are of the rest
       (A = that minimum; mass still normalised by the total count N).
  f  : binned Gaussian KDE of the values above A (Silverman bandwidth 0.9 min(sd, IQR/1.34) n^-1/5; histogram on a grid
       with bin width <= h/5, at most 65536 bins, smoothed with a Gaussian filter = binned KDE; the grid is limited to
       [q0.001 - 3 span, q0.999 + 3 span] (span = q0.999 - q0.001) so that a few huge outliers do not coarsen it; values
       outside the grid get the lfdr of the grid end).
  f0 (null_values is None): Efron's empirical null by central matching in its maximum-likelihood form (locfdr's
       truncated-normal fit): N(delta0, sigma0^2) is fitted by ML to the values in (A, B], B = q_center_frac (= the lower 80%),
       as a normal truncated to (A, B] (sufficient statistics, L-BFGS-B); the null scale c0 makes c0 N(delta0, sigma0^2) carry
       exactly the empirical mass of (A, B] (Efron's zero assumption: the lower 80% is null). Fallback (fewer than 20 values or
       a failed fit): delta0 = median, sigma0 = 1.4826 MAD (sd if 0), c0 = center_frac / Phi((B - delta0) / sigma0).
       Reported pi0 = mean lfdr over all values (= E_f[lfdr], the estimated null proportion).
       Why not the quadratic fit of log f (Efron's CM proper): it breaks on the point mass and on the decreasing,
       exponential-like body of u (fits gave delta0 = -7 for data with median 1); the ML form only needs the values.
  f0 (null_values given): empirical null = binned KDE of null_values on the same grid and the same bandwidth (max of the
       two Silverman bandwidths). c0 = pi0 is estimated conservatively (Storey-type, lambda at the null median): one-sided
       pi0 = min(1, P_values(v <= median(null)) / 0.5); two-sided pi0 = min(1, P_values(q25_null <= v <= q75_null) / 0.5).
       Non-null values inside these null-like regions only inflate pi0 (conservative = larger lfdr). Fewer than 5 finite
       null values -> central matching on `values`.
  lfdr = min(1, c0 f0 / f). one_sided=True (default; all CREDO statistics are 'large = suspicious'): lfdr = 1 at or below
       the null centre (delta0, or the null median); above it the ratio c0 f0 / f (bounded by 2, 0 where f = 0) is replaced by
       its f-weighted non-increasing isotonic fit (PAVA) and only then capped at 1. Because c0 f0 matches the data mass on
       (A, B], the f-weighted mean ratio there is 1, so the null bulk gets lfdr ~ 1 instead of the pointwise misfit
       wiggles of a normal against a skewed body; a larger statistic never gets a larger clean probability.
       Non-finite: +inf -> 0, -inf -> 1 (one-sided) / 0 (two-sided), NaN -> NaN.
initial_pi(ctx): per channel local_fdr of ctx.u over observed cells; pi = min(1, lfdr) on observed cells, 0 on missing cells.
absolute_clean(pi, obs, tau_abs, min_run): observed & pi >= tau_abs, restricted to per-channel runs of length >= min_run.
suspicious(pi, obs, max_gap): observed cells with pi < 0.5, per channel joined into runs; runs whose gap (cells between them)
  is <= max_gap are merged. -> list of (c, start, end_exclusive) sorted by (c, start).
"""

import numpy as np
import numba as nb
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.stats import norm

MAX_BINS = 65536
MIN_BINS = 256
ATOM_FRAC = 0.01
RATIO_CAP = 2.0


# ------------------------------------------------------------------------------------------------------------- helpers
@nb.njit(cache=True)
def _pava_decreasing(y, w):
    """weighted isotonic regression, non-increasing"""
    n = y.shape[0]
    val = np.empty(n)
    wt = np.empty(n)
    cnt = np.empty(n, np.int64)
    k = -1
    for i in range(n):
        k += 1
        val[k] = y[i]
        wt[k] = w[i]
        cnt[k] = 1
        while k > 0 and val[k - 1] < val[k]:  # violation of non-increasing order: pool
            ww = wt[k - 1] + wt[k]
            if ww > 0:
                val[k - 1] = (val[k - 1] * wt[k - 1] + val[k] * wt[k]) / ww
            else:
                val[k - 1] = 0.5 * (val[k - 1] + val[k])
            wt[k - 1] = ww
            cnt[k - 1] += cnt[k]
            k -= 1
    out = np.empty(n)
    p = 0
    for j in range(k + 1):
        for _ in range(cnt[j]):
            out[p] = val[j]
            p += 1
    return out


def _silverman(v):
    n = v.size
    if n < 2:
        return 0.0
    q25, q75 = np.percentile(v, [25, 75])
    sd = float(v.std())
    iqr = float(q75 - q25) / 1.34
    s = min(sd, iqr) if iqr > 0 else sd
    return 0.9 * s * n ** (-0.2) if s > 0 else 0.0


def _grid(vals_list):
    allv = np.concatenate(vals_list)
    q0, q1 = np.percentile(allv, [0.1, 99.9])
    span = max(q1 - q0, 0.0)
    lo = max(allv.min(), q0 - 3 * span)
    hi = min(allv.max(), q1 + 3 * span)
    if not hi > lo:
        c = 0.5 * (lo + hi)
        d = max(abs(c) * 1e-6, 1e-6)
        lo, hi = c - d, c + d
    return lo, hi


def _binned_kde(v, n_total, lo, hi, nbins, h):
    edges = np.linspace(lo, hi, nbins + 1)
    cnt, _ = np.histogram(v, bins=edges)
    dx = edges[1] - edges[0]
    f = cnt / (max(n_total, 1) * dx)
    sig = h / dx
    if sig > 0.3:
        f = gaussian_filter1d(f, sig, mode="constant", truncate=5.0)
    return f


def _log_mass(al, be):
    """log(Phi(be) - Phi(al)), al < be (al may be -inf)"""
    lb = log_ndtr(be)
    if not np.isfinite(al):
        return lb
    la = log_ndtr(al)
    if be > 0 and al > 0:  # upper tail: use survival functions for accuracy
        lsa, lsb = log_ndtr(-al), log_ndtr(-be)
        return lsa + np.log1p(-np.exp(min(lsb - lsa, -1e-300)))
    return lb + np.log1p(-np.exp(min(la - lb, -1e-300)))


def _truncnorm_mle(x, A, B):
    """MLE of N(mu, s^2) from the values x in (A, B] (normal truncated to (A, B]); sufficient statistics -> O(1) per step"""
    m = float(x.mean())
    s = float(x.std())
    if not s > 0:
        return None
    z = (x - m) / s
    n, S1, S2 = z.size, float(z.sum()), float((z * z).sum())
    a = (A - m) / s if np.isfinite(A) else -np.inf
    b = (B - m) / s

    def nll(p):
        mu, ls = p
        sg = np.exp(ls)
        lm = _log_mass((a - mu) / sg, (b - mu) / sg)
        if not np.isfinite(lm):
            return 1e300
        return n * ls + (S2 - 2 * mu * S1 + n * mu * mu) / (2 * sg * sg) + n * lm

    r = minimize(nll, x0=np.array([0.0, 0.0]), method="L-BFGS-B", bounds=[(-30.0, 30.0), (-6.0, 4.0)])
    mu, ls = r.x
    if not np.isfinite(r.fun):
        return None
    return m + s * mu, s * np.exp(ls)


def _central_matching(v, n_total, A, center_frac):
    """Efron central matching, MLE form: normal fitted to the values in (A, q_center_frac] (A = atom at the minimum, or
    -inf), i.e. to the lower center_frac of the values. Returns (delta0, sigma0, log c0, ok), c0 = matched null scale:
    c0 * N(delta0, sigma0^2) has the same mass on (A, B] as the data (c0 is the raw pi0; pi0 = min(1, c0) is reported).
    """
    B = float(np.quantile(v, center_frac)) if v.size else np.nan
    x = v[(v > A) & (v <= B)] if np.isfinite(A) else v[v <= B]
    if x.size >= 20:
        fit = _truncnorm_mle(x, A, B)
        if fit is not None:
            d0, s0 = fit
            if np.isfinite(d0) and s0 > 0:
                lm = _log_mass((A - d0) / s0 if np.isfinite(A) else -np.inf, (B - d0) / s0)
                if np.isfinite(lm):
                    return float(d0), float(s0), float(np.log(x.size / n_total) - lm), True
    d0 = float(np.median(v))
    s0 = 1.4826 * float(np.median(np.abs(v - d0)))
    if not s0 > 0:
        s0 = float(np.std(v))
    if not s0 > 0:
        return d0, 0.0, 1.0, False
    c0 = center_frac / max(norm.cdf((B - d0) / s0), 1e-12)
    return d0, s0, float(np.log(c0)), False


# ----------------------------------------------------------------------------------------------------------------- API
def local_fdr(values, null_values=None, center_frac=0.8, one_sided=True, return_info=False):
    """Efron local fdr of each value (same shape as `values`), in [0, 1]. See module docstring."""
    values = np.asarray(values, np.float64)
    out = np.full(values.shape, np.nan)
    flat = values.ravel()
    fin = np.isfinite(flat)
    res = out.reshape(-1)
    res[np.isposinf(flat)] = 0.0
    res[np.isneginf(flat)] = 1.0 if one_sided else 0.0
    v = flat[fin]
    N = v.size
    info = dict(
        n=int(N), method=None, delta0=np.nan, sigma0=np.nan, pi0=np.nan, atom=np.nan, atom_frac=0.0
    )
    nv = None
    if null_values is not None:
        nv = np.asarray(null_values, np.float64).ravel()
        nv = nv[np.isfinite(nv)]
        if nv.size < 5:
            nv = None
    if N < 5:
        res[fin] = 1.0
        info["method"] = "too_few"
        return (out, info) if return_info else out

    vmin = float(v.min())
    atom_frac = float(np.mean(v == vmin))
    A = (
        vmin if atom_frac >= ATOM_FRAC else -np.inf
    )  # point mass at the minimum (probes with z = 0 everywhere)
    vc = v[v > A] if np.isfinite(A) else v
    if np.isfinite(A):
        info.update(atom=vmin, atom_frac=atom_frac)
    if vc.size < 5:
        res[fin] = 1.0
        info["method"] = "atom_only"
        return (out, info) if return_info else out

    lo, hi = _grid([vc] if nv is None else [vc, nv])
    h = _silverman(vc) if nv is None else max(_silverman(vc), _silverman(nv))
    if not h > 0:
        h = (hi - lo) / 200.0
    nbins = int(np.clip(np.ceil((hi - lo) / (h / 5.0)), MIN_BINS, MAX_BINS))
    dx = (hi - lo) / nbins
    h = max(h, 2 * dx)
    g = lo + dx * (np.arange(nbins) + 0.5)
    f = _binned_kde(vc, N, lo, hi, nbins, h)  # density of the continuous part, mass n_cont / N

    if nv is None:
        d0, s0, lc0, ok = _central_matching(v, N, A, center_frac)
        info.update(
            method="central_matching" if ok else "cm_fallback", delta0=d0, sigma0=s0, log_null_scale=lc0
        )
        if s0 > 0:
            lf0 = norm.logpdf(g, d0, s0) + lc0
        else:  # degenerate point-mass null
            lf0 = np.where(np.abs(g - d0) <= dx, -np.log(dx), -np.inf) + lc0
        centre = d0
    else:
        f0 = _binned_kde(nv, nv.size, lo, hi, nbins, h)
        mn = float(np.median(nv))
        if one_sided:
            c0 = min(1.0, float(np.mean(v <= mn)) / 0.5)
        else:
            a, b = np.percentile(nv, [25, 75])
            c0 = min(1.0, float(np.mean((v >= a) & (v <= b))) / 0.5)
        c0 = max(c0, 1e-6)
        info.update(
            method="empirical_null",
            delta0=mn,
            sigma0=float(np.std(nv)),
            log_null_scale=float(np.log(c0)),
        )
        with np.errstate(divide="ignore"):
            lf0 = np.log(c0) + np.log(f0)
        centre = mn

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        lr = lf0 - np.log(f)
        ratio = np.where(
            f > 0, np.exp(np.minimum(lr, np.log(RATIO_CAP))), 0.0
        )  # no data at a grid point -> 0
    ratio = np.where(np.isfinite(ratio), ratio, 0.0)
    if one_sided:
        lf = ratio.copy()
        right = g > centre
        lf[~right] = 1.0
        if right.any():  # f-weighted isotonic (non-increasing) fit of the ratio
            lf[right] = _pava_decreasing(lf[right], f[right] + 1e-300)
    else:
        lf = ratio
    lf = np.minimum(1.0, lf)
    vals = np.clip(np.interp(v, g, lf), 0.0, 1.0)
    if np.isfinite(A):
        vals[v <= A] = 1.0
    res[fin] = vals
    info["pi0"] = float(vals.mean())  # E_f[lfdr] = estimated null proportion
    return (out, info) if return_info else out


def initial_pi(ctx, center_frac=0.8):
    """A3: pi = min(1, lfdr(u)) per channel on observed cells, 0 on missing cells. Per-channel null fits -> ctx.meta['lfdr_a3']"""
    T, C = ctx.u.shape
    pi = np.zeros((T, C))
    infos = []
    for c in range(C):
        m = ctx.obs[:, c]
        if not m.any():
            infos.append(None)
            continue
        lf, info = local_fdr(ctx.u[m, c], center_frac=center_frac, return_info=True)
        pi[m, c] = np.minimum(1.0, lf)
        infos.append(info)
    if isinstance(getattr(ctx, "meta", None), dict):
        ctx.meta["lfdr_a3"] = infos
    return pi


def _runs(m):
    """starts, ends (exclusive) of True runs of a 1-D bool array"""
    d = np.diff(np.concatenate(([0], m.view(np.int8) if m.dtype == bool else m.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def absolute_clean(pi, obs, tau_abs=0.95, min_run=16):
    """(T, C) bool: observed, pi >= tau_abs, inside a per-channel run of such cells of length >= min_run"""
    ok = obs & (pi >= tau_abs)
    out = np.zeros_like(ok)
    for c in range(ok.shape[1]):
        s, e = _runs(np.ascontiguousarray(ok[:, c]))
        for a, b in zip(s[(e - s) >= min_run], e[(e - s) >= min_run]):
            out[a:b, c] = True
    return out


def suspicious(pi, obs, max_gap=4, thr=0.5):
    """list of (c, start, end_exclusive): runs of observed cells with pi < thr, merged when <= max_gap cells apart"""
    segs = []
    sus = obs & (pi < thr)
    for c in range(sus.shape[1]):
        s, e = _runs(np.ascontiguousarray(sus[:, c]))
        if s.size == 0:
            continue
        keep = np.ones(s.size, bool)
        keep[1:] = (s[1:] - e[:-1]) > max_gap  # a new segment starts where the gap exceeds max_gap
        starts = s[keep]
        ends = e[np.r_[np.flatnonzero(keep)[1:] - 1, s.size - 1]]
        segs.extend((int(c), int(a), int(b)) for a, b in zip(starts, ends))
    return segs
