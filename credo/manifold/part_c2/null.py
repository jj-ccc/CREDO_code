import math

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_ndtr, ndtr
from scipy.stats import norm

from ..part_a.lfdr import _log_mass, _pava_decreasing, _silverman

TYPES = ("spike", "level", "ramp", "gain", "noise", "struct", "stuck", "shift")
TWO_SIDED = ("level", "ramp", "gain", "stuck")
ONE_SIDED = ("noise", "struct", "shift")
LEN_EDGES = (4, 16, 64, 256)  # buckets 1-3, 4-15, 16-63, 64-255, >= 256
BUCKETS = ("1-3", "4-15", "16-63", "64-255", ">=256")
LONG_SHARE = False
T_NU = None
MIN_GROUP = 200
BAND_TWO = (0.25, 0.75)  # middle 50 % of |Z|
BAND_ONE = (0.15, 0.65)  # lower / middle 50 % of the positive part
BAND_CELL = (0.25, 0.75)  # middle 50 % of the z_loc cells (two-parameter fit)
RATIO_CAP = 2.0
MAX_CELLS = 2_000_000
MAX_BINS = 65536
MIN_BINS = 256


# --------------------------------------------------------------------------------------------------------- helpers
def length_bucket(L):
    """bucket index 0..4 of segment length(s) L"""
    return np.searchsorted(np.asarray(LEN_EDGES), np.asarray(L), side="right")


def seg_len(sg):
    return int(sg.e - sg.s)


def seg_obs(sg):
    n = sg.params.get("n_obs") if isinstance(sg.params, dict) else None
    return int(n) if n is not None else seg_len(sg)


def _merge_buckets(counts, min_n=MIN_GROUP):
    """counts (5,) -> list of lists of bucket indices (non-empty buckets only), adjacent buckets merged until each group
    has >= min_n or only one group is left (smallest group first, merged into its smaller neighbour)."""
    groups = [[b] for b in range(len(counts)) if counts[b] > 0]
    n = [int(counts[b]) for b in range(len(counts)) if counts[b] > 0]
    while len(groups) > 1 and min(n) < min_n:
        i = int(np.argmin(n))
        if i == 0:
            j = 1
        elif i == len(groups) - 1:
            j = i - 1
        else:
            j = i - 1 if n[i - 1] <= n[i + 1] else i + 1
        a, b = min(i, j), max(i, j)
        groups[a] = groups[a] + groups[b]
        n[a] += n[b]
        del groups[b], n[b]
    return groups


def _fit_sigma_halfnormal(u, a, b):
    """ML sigma of N(0, sigma^2) restricted to the band [a, b] (0 <= a < b), from the values u in the band. The fold
    factor cancels in the conditional likelihood, so this serves both the folded and the one-sided null.
    """
    x = u[(u >= a) & (u <= b)]
    if x.size < 5 or not b > a:
        return None
    S2 = float(np.sum(x * x))
    n = x.size

    def nll(ls):
        sg = math.exp(ls)
        lm = _log_mass(a / sg, b / sg)
        if not np.isfinite(lm):
            return 1e300
        return n * ls + S2 / (2 * sg * sg) + n * lm

    sd = math.sqrt(S2 / n) if S2 > 0 else 1.0
    r = minimize_scalar(
        nll, bounds=(math.log(sd) - 8.0, math.log(sd) + 8.0), method="bounded", options=dict(xatol=1e-6)
    )
    if not np.isfinite(r.fun):
        return None
    return float(math.exp(r.x))


def _fit_band_2p(x, a, b):
    """ML (delta0, sigma0) of N(delta0, sigma0^2) truncated to [a, b] from the values x in the band; Nelder-Mead on
    (mu, log sigma) from the robust start (median, IQR / 1.349 of the band-implied normal), sufficient statistics.
    """
    n = x.size
    S1, S2 = float(x.sum()), float((x * x).sum())

    def nll(p):
        mu, ls = p
        sg = math.exp(ls)
        lm = _log_mass((a - mu) / sg, (b - mu) / sg)
        if not np.isfinite(lm):
            return 1e300
        return n * ls + (S2 - 2 * mu * S1 + n * mu * mu) / (2 * sg * sg) + n * lm

    mu0 = 0.5 * (a + b)
    s0 = max((b - a) / 1.349, 1e-6)
    best = None
    for st in (
        (mu0, math.log(s0)),
        (float(np.median(x)), math.log(s0 * 1.5)),
        (mu0, math.log(s0 * 0.7)),
    ):
        r = minimize(
            nll,
            x0=np.array(st),
            method="Nelder-Mead",
            options=dict(xatol=1e-7, fatol=1e-9, maxiter=4000),
        )
        if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        return None
    mu, ls = best.x
    return float(mu), float(math.exp(ls))


def central_match(values, band=BAND_TWO, fit_center=True, side="two", n_total=None):
    """Efron central matching (ML form). Returns dict(delta0, sigma0, c0, pi0, n, n_band, a, b, ok).
    fit_center=True : two-parameter truncated-normal ML fit of N(delta0, sigma0^2) to the values in [q_lo, q_hi] of
                      `values` (signed; the classic form, for unselected populations, e.g. the z_loc cells).
    fit_center=False: delta0 = 0; side='two' folds u = |values|, side='one' uses u = values > 0; sigma0 by the ML fit
                      of the (half-)normal truncated to [q_lo, q_hi] of u (u > 0 only for side='one').
    c0 = (n_band / n_total) / P0(band) (n_total defaults to the number of finite values); pi0 = min(1, c0).
    """
    v = np.asarray(values, np.float64).ravel()
    v = v[np.isfinite(v)]
    N = int(v.size if n_total is None else n_total)
    out = dict(
        delta0=0.0,
        sigma0=np.nan,
        c0=np.nan,
        pi0=np.nan,
        n=int(v.size),
        n_band=0,
        a=np.nan,
        b=np.nan,
        ok=False,
    )
    if v.size < 10 or N <= 0:
        return out
    if fit_center:
        a, b = np.quantile(v, band)
        x = v[(v > a) & (v <= b)]
        fit = _fit_band_2p(x, a, b) if x.size >= 20 else None
        if fit is None:
            d0 = float(np.median(v))
            s0 = 1.4826 * float(np.median(np.abs(v - d0))) or float(np.std(v))
            ok = False
        else:
            (d0, s0), ok = fit, True
        if not s0 > 0:
            return out
        mass = float(ndtr((b - d0) / s0) - ndtr((a - d0) / s0))
        c0 = (x.size / N) / max(mass, 1e-300)
        out.update(
            delta0=float(d0),
            sigma0=float(s0),
            c0=float(c0),
            pi0=float(min(1.0, c0)),
            n_band=int(x.size),
            a=float(a),
            b=float(b),
            ok=ok,
        )
        return out
    u = np.abs(v) if side == "two" else v[v > 0]
    if u.size < 10:
        return out
    a, b = np.quantile(u, band)
    s0 = _fit_sigma_halfnormal(u, a, b)
    ok = s0 is not None
    if not ok:
        s0 = float(np.sqrt(np.mean(u * u)))
    if not s0 > 0:
        return out
    nb = int(np.sum((u >= a) & (u <= b)))
    fold = 2.0 if side == "two" else 1.0
    mass = fold * float(ndtr(b / s0) - ndtr(a / s0))
    c0 = (nb / N) / max(mass, 1e-300)
    out.update(
        delta0=0.0,
        sigma0=float(s0),
        c0=float(c0),
        pi0=float(min(1.0, c0)),
        n_band=nb,
        a=float(a),
        b=float(b),
        ok=ok,
    )
    return out


def _kde_grid(u, n_total, reflect):
    """binned Gaussian KDE of u (density relative to n_total) on a grid; reflect=True: reflected at 0 (u >= 0)."""
    u = u[np.isfinite(u)]
    q0, q1 = np.percentile(u, [0.1, 99.9]) if u.size else (0.0, 1.0)
    span = max(q1 - q0, 1e-6)
    h = _silverman(u) if u.size >= 2 else 0.0
    if not h > 1e-9 * max(1.0, abs(float(np.median(u))) if u.size else 1.0):
        h = max(0.1, 0.05 * span)  # spread) gave h ~ 1e-15 -> zero-width grid, dx = 0, crash
    hi_d = min(float(u.max()), q1 + 3 * span) if u.size else 1.0
    lo_d = 0.0 if reflect else max(float(u.min()), q0 - 3 * span)
    lo = lo_d if reflect else lo_d - 6 * h
    hi = hi_d + 6 * h
    nb = int(np.clip(np.ceil((hi - lo) / (h / 5.0)), MIN_BINS, MAX_BINS))
    edges = np.linspace(lo, hi, nb + 1)
    dx = edges[1] - edges[0]
    cnt, _ = np.histogram(u, bins=edges)
    f = cnt / (max(n_total, 1) * dx)
    sig = max(h, 2 * dx) / dx
    f = gaussian_filter1d(f, sig, mode="reflect" if reflect else "constant", truncate=5.0)
    g = lo + dx * (np.arange(nb) + 0.5)
    return g, f


def _lfdr_from_grid(g, f, lf0, uq, pos):
    """lfdr at uq from grid densities: ratio exp(lf0)/f capped at RATIO_CAP, f-weighted non-increasing PAVA on grid
    points with g > 0 (pos mask), capped at 1, interpolated (beyond the grid: end values)."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        lr = lf0 - np.log(f)
        ratio = np.where(f > 0, np.exp(np.minimum(lr, math.log(RATIO_CAP))), 0.0)
    ratio = np.where(np.isfinite(ratio), ratio, 0.0)
    lf = np.ones_like(ratio)
    if pos.any():
        lf[pos] = _pava_decreasing(
            np.ascontiguousarray(ratio[pos]), np.ascontiguousarray(f[pos] + 1e-300)
        )
    lf = np.minimum(1.0, lf)
    return np.clip(np.interp(uq, g, lf), 0.0, 1.0)


PM = dict(spike=1.0, level=1.0, ramp=2.0, gain=1.0, noise=1.0, struct=1.0, stuck=1.0, shift=1.0)
_GL_X, _GL_W = np.polynomial.legendre.leggauss(48)
V_BAND = 0.1  # sigma0 matched on v in [0.1, 1] (least significant 90 % of the null)
PI0_LAMBDA = 0.5  # pi0 = #(v >= 0.5) / (0.5 n)  (Storey, lambda at the null median)
MIN_FIT = 20  # groups with 20..199 segments: sigma0 = max(1, fit), pi0 = 1
SIGMA_GRID = np.geomspace(0.15, 6.0, 321)


def _ystar(k):
    """y > 0 with e^y - 1 - y = k (vectorised bisection)"""
    k = np.asarray(k, np.float64)
    lo = np.zeros_like(k)
    hi = np.full_like(k, 60.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        big = np.expm1(mid) - mid > k
        hi = np.where(big, mid, hi)
        lo = np.where(big, lo, mid)
    return 0.5 * (lo + hi)


def selection_threshold(segs, T_total):
    """per-segment truncation point c_j of the null statistic implied by the PELT rule 'cost gain >= beta_m',
    beta_m = 2 (1 + p_m) log T, in Z units (params n_obs = counted cells n, L_eff from segment.py):
      level, gain : gain = Z_white^2 / 2 with Z = Z_white sqrt(L_eff / n)      -> |Z| >= sqrt(2 beta) sqrt(L_eff / n)
      ramp        : gain = |(Z_a, Z_b)|^2 / 2 over the 2-d LS projection        -> radius r = sqrt(2 beta) sqrt(L_eff / n)
      noise       : gain = n/2 (m - 1 - log m), Z = log m sqrt(n / 2)         -> Z >= y*(2 beta / n) sqrt(n / 2)
      struct      : same gain on z_blk, Z = log m sqrt(L_eff / 2)             -> Z >= y*(2 beta / n) sqrt(L_eff / 2)
      shift       : Z = sqrt(2 dC), dC = gain                                 -> Z >= sqrt(2 beta)
    Returns c (n,) (0 for two-sided / -inf for one-sided types when params are missing: no adjustment).
    """
    logT = math.log(max(int(T_total), 2))
    c = np.zeros(len(segs))
    for i, sg in enumerate(segs):
        t = sg.type
        P = sg.params if isinstance(sg.params, dict) else {}
        beta = 2.0 * (1.0 + PM.get(t, 1.0)) * logT
        from . import segment as _sgm

        if _sgm.PEN_HALF and t in ("level", "ramp", "gain"):
            beta *= 0.5
        n = P.get("n_obs")
        Le = P.get("L_eff")
        if P.get("bypass"):
            c[i] = -np.inf if t in ONE_SIDED else 0.0
        elif t == "stuck" and P.get("forced"):
            c[i] = 0.0
        elif t in ("level", "gain", "ramp", "stuck"):
            c[i] = math.sqrt(2 * beta * Le / n) if (n and Le is not None and n > 0 and Le > 0) else 0.0
        elif t == "noise":
            c[i] = float(_ystar(2 * beta / n)) * math.sqrt(n / 2.0) if n else -np.inf
        elif t == "struct":
            c[i] = float(_ystar(2 * beta / n)) * math.sqrt(Le / 2.0) if (n and Le) else -np.inf
        elif t == "shift":
            c[i] = math.sqrt(2 * beta) if P else -np.inf
    return c


def _logQ(x):
    return log_ndtr(-np.asarray(x, np.float64))


def _ramp_log_surv(u, r):
    """log P(|X| >= u | X^2 + Y^2 >= r^2), X, Y iid N(0, 1) (u, r >= 0; vectorised)"""
    u = np.asarray(u, np.float64)
    r = np.asarray(r, np.float64)
    lnum = math.log(2.0) + _logQ(np.maximum(u, r))
    inner = u < r
    if inner.any():
        ui, ri = u[inner], r[inner]
        half = 0.5 * (ri - ui)
        mid = 0.5 * (ri + ui)
        x = mid[:, None] + half[:, None] * _GL_X[None, :]
        y = np.sqrt(np.maximum(ri[:, None] ** 2 - x * x, 0.0))
        lt = (
            np.log(_GL_W)[None, :] + norm.logpdf(x) + math.log(2.0) + log_ndtr(-y)
        )  # log-space quadrature
        mx = lt.max(1)
        linteg = (
            math.log(2.0)
            + mx
            + np.log(np.sum(np.exp(lt - mx[:, None]), 1))
            + np.log(np.maximum(half, 1e-300))
        )
        lnum[inner] = np.logaddexp(lnum[inner], linteg)
    return lnum + 0.5 * r * r


def selected_tail(Z, c, sigma, kind):
    """selection-adjusted tail probability v = P0(statistic >= observed | selected) under the null N(0, sigma^2):
    kind 'two' (|Z|, truncation |Z| >= c), 'one' (Z, truncation Z >= c), 'ramp' (|Z| given radius >= c). In [0, 1].
    """
    Z = np.asarray(Z, np.float64)
    c = np.asarray(c, np.float64)
    if kind == "two":
        lv = _logQ(np.abs(Z) / sigma) - _logQ(np.maximum(c, 0.0) / sigma)
    elif kind == "one":
        lv = _logQ(Z / sigma) - _logQ(c / sigma)
    else:
        lv = _ramp_log_surv(np.abs(Z) / sigma, np.maximum(c, 0.0) / sigma)
    return np.exp(np.minimum(lv, 0.0))


MAX_FIT_SEGS = 20_000


def _ks_band(Z, c, sg, kind, band):
    v = selected_tail(Z, c, sg, kind)
    vb = np.sort(v[v >= band])
    m = vb.size
    if m < 15:
        return np.inf
    u = (vb - band) / (1.0 - band)
    i = np.arange(1, m + 1)
    return max(float(np.max(i / m - u)), float(np.max(u - (i - 1) / m)))


def _flat_sigma(Z, c, kind, band=V_BAND, grid=SIGMA_GRID):
    """central matching on the selection-adjusted scale: sigma0 that makes the tail probabilities v in the
    null-dominated band [band, 1] uniform (minimum Kolmogorov distance of the conditional ECDF to U[band, 1]).
    Coarse-to-fine search over `grid` (every 8th point, then the fine points around the best); at most MAX_FIT_SEGS
    segments (fixed-seed subsample) enter the fit."""
    Z = np.asarray(Z, np.float64)
    c = np.asarray(c, np.float64)
    if Z.size > MAX_FIT_SEGS:
        sel = np.random.default_rng(0).choice(Z.size, MAX_FIT_SEGS, replace=False)
        Z, c = Z[sel], c[sel]
    coarse = np.arange(0, grid.size, 8)
    Dc = np.array([_ks_band(Z, c, grid[k], kind, band) for k in coarse])
    if not np.isfinite(Dc).any():
        return 1.0, np.inf
    k0 = int(coarse[int(np.argmin(Dc))])
    best = (np.inf, 1.0)
    for sg in grid[max(0, k0 - 8) : min(grid.size, k0 + 9)]:
        D = _ks_band(Z, c, sg, kind, band)
        if D < best[0]:
            best = (D, float(sg))
    return best[1], best[0]


def _flat_sigma_full(Z, c, kind, band=V_BAND, grid=SIGMA_GRID):
    """exhaustive version of _flat_sigma (reference)"""
    best = (np.inf, 1.0)
    for sg in grid:
        v = selected_tail(Z, c, sg, kind)
        vb = np.sort(v[v >= band])
        m = vb.size
        if m < 20:
            continue
        u = (vb - band) / (1.0 - band)
        i = np.arange(1, m + 1)
        D = max(float(np.max(i / m - u)), float(np.max(u - (i - 1) / m)))
        if D < best[0]:
            best = (D, float(sg))
    return best[1], best[0]


def _mle_sigma(Z, c, kind, s_pilot, band=V_BAND, iters=2):
    """refines the pilot sigma by maximum likelihood (Efron's ML form of central matching): the band is fixed in data
    space at the pilot, segment j contributes iff c_j <= u_j <= b_j with Q(b_j / s_p) = band Q(c_j / s_p), and its density
    is the null normal truncated to [c_j, b_j] (u = |Z| two-sided, Z one-sided). Not used for ramp (2-d selection).
    """
    if kind not in ("two", "one"):
        return s_pilot
    u = np.abs(Z) if kind == "two" else np.asarray(Z, np.float64)
    lo = np.maximum(c, 0.0) if kind == "two" else np.asarray(c, np.float64)
    sp = float(s_pilot)
    for _ in range(iters):
        lb = np.log(band) + _logQ(lo / sp)  # log Q(b / sp)
        b = sp * (-norm.ppf(np.exp(lb)))
        m = (u >= lo) & (u <= b) & np.isfinite(b)
        if m.sum() < 20:
            return sp
        um, lm, bm = u[m], lo[m], b[m]

        def nll(ls):
            sg = math.exp(ls)
            mass = ndtr(-lm / sg) - ndtr(-bm / sg)
            if np.any(mass <= 0):
                return 1e300
            return float(np.sum(ls + 0.5 * (um / sg) ** 2 + np.log(mass)))

        r = minimize_scalar(
            nll,
            bounds=(math.log(sp) - 2.0, math.log(sp) + 2.0),
            method="bounded",
            options=dict(xatol=1e-6),
        )
        if not np.isfinite(r.fun):
            return sp
        sp = float(math.exp(r.x))
    return sp


def _group_lfdr(Z, side, n_min=MIN_GROUP, theoretical=False, c=None, kind=None, sigma_fixed=None):
    """lfdr of the Z values of one group (+ diagnostics); see module docstring (selection-adjusted central matching)."""
    Z = np.asarray(Z, np.float64)
    n = Z.size
    kind = kind or side
    c = np.full(n, 0.0 if kind != "one" else -np.inf) if c is None else np.asarray(c, np.float64)
    out = np.ones(n)
    fin = np.isfinite(Z)
    out[np.isposinf(Z)] = 0.0
    out[np.isneginf(Z)] = 1.0 if side == "one" else 0.0
    info = dict(n=int(n), side=side, method=None, delta0=0.0, sigma0=1.0, pi0=1.0, null_scale=1.0)
    if not fin.any():
        info["method"] = "empty"
        return out, info
    zf, cf = Z[fin], c[fin]
    if sigma_fixed is not None and np.isfinite(sigma_fixed) and not theoretical:
        s0, method = float(sigma_fixed), "central_matching_sel"
        info.update(shared_sigma=True)
    elif zf.size >= n_min and not theoretical:
        s_p, D = _flat_sigma(zf, cf, kind)
        s0 = _mle_sigma(zf, cf, kind, s_p)
        method = "central_matching_sel"
        info.update(ks=float(D), sigma_pilot=float(s_p))
    elif zf.size >= MIN_FIT:
        s_p, D = _flat_sigma(zf, cf, kind)
        s_fit = _mle_sigma(zf, cf, kind, s_p)
        s0, method = max(1.0, s_fit), "small_group_max1"
        info.update(ks=float(D), sigma_fit=float(s_fit))
    else:
        s0, method = 1.0, "theoretical"
    v = selected_tail(zf, cf, s0, kind)
    pi0 = (
        float(min(1.0, np.mean(v >= PI0_LAMBDA) / (1.0 - PI0_LAMBDA)))
        if method == "central_matching_sel"
        else 1.0
    )
    w = -norm.ppf(np.clip(v, 1e-300, 1.0 - 1e-15))  # null N(0, 1); large w = suspicious
    g, f = _kde_grid(w, w.size, reflect=False)
    lf0 = math.log(max(pi0, 1e-12)) + norm.logpdf(g)
    lw = _lfdr_from_grid(g, f, lf0, w, g > 0)
    lw[w <= 0] = 1.0
    out[fin] = lw
    sel = np.isfinite(cf) & (cf > 0)
    info.update(
        method=method,
        sigma0=float(s0),
        pi0=float(pi0),
        null_scale=float(pi0),
        sel_threshold_median=float(np.median(cf[sel])) if sel.any() else 0.0,
        frac_below_threshold=(
            float(np.mean(np.abs(zf[sel]) < cf[sel] * (1 - 1e-9))) if sel.any() else 0.0
        ),
    )
    return out, info


def _lag1(z, obs):
    """lag-1 autocorrelation of z over adjacent observed cells of each channel; cells beyond the 0.5 / 99.5 %
    quantiles are dropped (spikes do not drive it)."""
    z = np.asarray(z, np.float64)
    ok = np.asarray(obs, bool) & np.isfinite(z)
    if ok.sum() < 20:
        return 0.0
    lo, hi = np.quantile(z[ok], [0.005, 0.995])
    ok &= (z >= lo) & (z <= hi)
    a, b = z[:-1], z[1:]
    m = ok[:-1] & ok[1:]
    if m.sum() < 20:
        return 0.0
    x, y = a[m], b[m]
    mu = 0.5 * (x.mean() + y.mean())
    den = math.sqrt(float(np.sum((x - mu) ** 2)) * float(np.sum((y - mu) ** 2)))
    return float(np.sum((x - mu) * (y - mu)) / den) if den > 0 else 0.0


def spike_cell_null(z_loc, obs, seed=0):
    """central matching (two-parameter) on all observed z_loc cells + lag-1 autocorrelation."""
    z = np.asarray(z_loc, np.float64)
    ok = np.asarray(obs, bool) & np.isfinite(z)
    v = z[ok]
    if v.size > MAX_CELLS:
        v = np.random.default_rng(seed).choice(v, MAX_CELLS, replace=False)
    cm = central_match(v, band=BAND_CELL, fit_center=True)
    if not (cm["sigma0"] > 0) or not (cm["pi0"] > 0):
        cm.update(delta0=0.0, sigma0=1.0, c0=1.0, pi0=1.0, ok=False)
    cm["rho1"] = float(np.clip(_lag1(z, obs), -0.9, 0.9))
    cm["n_cells"] = int(ok.sum())
    return cm


def _odds_vector(segs, odds_mult):
    n = len(segs)
    m = np.ones(n)
    if odds_mult is None:
        return m
    if isinstance(odds_mult, dict):
        for k, v in odds_mult.items():
            if isinstance(k, (int, np.integer)) and 0 <= int(k) < n:
                m[int(k)] = float(v)
        keyed = {
            (int(k[0]), int(k[1]), int(k[2])): float(v)
            for k, v in odds_mult.items()
            if isinstance(k, tuple)
        }
        if keyed:
            for i, sg in enumerate(segs):
                m[i] *= keyed.get((int(sg.c), int(sg.s), int(sg.e)), 1.0)
        return m
    a = np.asarray(odds_mult, np.float64).ravel()
    assert a.size == n, "odds_mult must have one entry per segment"
    return np.where(np.isfinite(a) & (a > 0), a, 1.0)


# ------------------------------------------------------------------------------------------------------------- API
def posterior(segs, z_loc, obs, shift_odds=0.5, odds_mult=None, min_group=MIN_GROUP, select_adjust=True):
    """lfdr (n,), p (n,), info dict(groups=[...], seg_group (n,) group index or -1 (stuck), spike_null, n_obs,
    n_segments, theoretical_all). See module docstring."""
    if isinstance(T_NU, H1Spec):
        return posterior_h1(
            segs,
            z_loc,
            obs,
            T_NU,
            shift_odds=shift_odds,
            odds_mult=odds_mult,
            select_adjust=select_adjust,
        )
    if T_NU is not None:
        return posterior_t(
            segs,
            z_loc,
            obs,
            T_NU,
            shift_odds=shift_odds,
            odds_mult=odds_mult,
            select_adjust=select_adjust,
        )
    n = len(segs)
    lfdr = np.ones(n)
    seg_group = np.full(n, -1, np.int64)
    obs = np.asarray(obs, bool)
    n_obs = int(obs.sum())
    types = np.array([sg.type for sg in segs], dtype=object)
    Ls = np.array([seg_len(sg) for sg in segs], np.int64)
    Zs = np.array([float(sg.Z) for sg in segs], np.float64)
    bk = length_bucket(Ls) if n else np.zeros(0, np.int64)
    T_total = int(np.asarray(z_loc).shape[0])
    if select_adjust:
        cth = selection_threshold(segs, T_total)
    else:  # no adjustment: plain (folded / one-sided) tail probabilities
        cth = np.where(np.isin(types, ONE_SIDED), -np.inf, 0.0) if n else np.zeros(0)
    groups = []
    stuck = types == "offlevel"
    lfdr[stuck] = 0.0
    n_ns = int((~stuck).sum())
    theo_all = n_ns < min_group
    spike_null = None
    for m in TYPES:
        idx_m = np.flatnonzero(types == m)
        if idx_m.size == 0:
            continue
        if m == "spike":
            spike_null = spike_cell_null(z_loc, obs)
            d, s, r1, pi0 = (
                spike_null["delta0"],
                spike_null["sigma0"],
                spike_null["rho1"],
                spike_null["pi0"],
            )
            L = Ls[idx_m].astype(np.float64)
            vL = np.maximum(0.1, 1.0 + 2.0 * r1 * (L - 1.0) / L)
            Z = Zs[idx_m]
            u = np.abs(Z - d * np.sqrt(L)) / (s * np.sqrt(vL))
            fin = np.isfinite(u)
            lf = np.where(np.isposinf(np.abs(Z)), 0.0, 1.0)
            scale = n_obs * pi0 / max(idx_m.size, 1)
            if fin.any():
                g, f = _kde_grid(u[fin], fin.sum(), reflect=True)
                lf0 = math.log(2.0 * scale) + norm.logpdf(g)
                lf[fin] = _lfdr_from_grid(g, f, lf0, u[fin], g >= 0)
            lfdr[idx_m] = lf
            seg_group[idx_m] = len(groups)
            groups.append(
                dict(
                    type="spike",
                    buckets=["1-3"],
                    n=int(idx_m.size),
                    method="cells",
                    side="two",
                    delta0=float(d),
                    sigma0=float(s),
                    pi0=float(pi0),
                    null_scale=float(scale),
                    rho1=float(r1),
                    n_cells=spike_null["n_cells"],
                )
            )
            continue
        side = "two" if m in TWO_SIDED else "one"
        counts = np.bincount(bk[idx_m], minlength=len(BUCKETS))
        kind = "ramp" if (m == "ramp" and select_adjust) else side
        s_short = None
        if LONG_SHARE and m in (
            "level",
            "ramp",
            "gain",
        ):
            ish = idx_m[np.isin(bk[idx_m], [1, 2])]
            zs, cs = Zs[ish], cth[ish]
            ok = np.isfinite(zs)
            if ok.sum() >= MIN_FIT and not theo_all:
                sp, _D = _flat_sigma(zs[ok], cs[ok], kind)
                s_short = float(_mle_sigma(zs[ok], cs[ok], kind, sp))
        for gb in _merge_buckets(counts, min_group):
            idx = idx_m[np.isin(bk[idx_m], gb)]
            sf = s_short if (s_short is not None and set(gb) <= {3, 4}) else None
            lf, gi = _group_lfdr(
                Zs[idx], side, min_group, theoretical=theo_all, c=cth[idx], kind=kind, sigma_fixed=sf
            )
            lfdr[idx] = lf
            seg_group[idx] = len(groups)
            gi.update(type=m, buckets=[BUCKETS[b] for b in gb])
            groups.append(gi)
    p = 1.0 - lfdr
    mult = _odds_vector(segs, odds_mult)
    mult = mult * np.where(types == "shift", float(shift_odds), 1.0) if n else mult
    adj = (mult != 1.0) & (p > 0) & (p < 1)
    if adj.any():
        o = p[adj] / (1.0 - p[adj]) * mult[adj]
        p[adj] = o / (1.0 + o)
    lfdr = 1.0 - p
    info = dict(
        groups=groups,
        seg_group=seg_group,
        spike_null=spike_null,
        n_obs=n_obs,
        n_segments=n,
        theoretical_all=bool(theo_all),
    )
    return lfdr, p, info


def accept(segs, lfdr, n_obs, alpha=0.02, info=None):
    """bool (n,): longest prefix of the lfdr-ascending order with sum lfdr_j L_j / n_obs <= alpha. With info (from
    posterior) the estimated FMR overall ('est_fmr') and per group ('est_fmr', 'n_accepted') are written into it.
    """
    lfdr = np.asarray(lfdr, np.float64)
    n = lfdr.size
    acc = np.zeros(n, bool)
    if n == 0 or n_obs <= 0:
        if info is not None:
            info["est_fmr"] = 0.0
            info["n_accepted"] = 0
        return acc
    L = np.array([seg_obs(sg) for sg in segs], np.float64)
    lf = np.where(np.isfinite(lfdr), lfdr, 1.0)
    order = np.argsort(lf, kind="stable")
    cum = np.cumsum(lf[order] * L[order]) / float(n_obs)
    k = int(np.searchsorted(cum, alpha * (1 + 1e-12), side="right"))
    acc[order[:k]] = True
    if info is not None:
        info["alpha"] = float(alpha)
        info["est_fmr"] = float(np.sum(lf[acc] * L[acc]) / n_obs)
        info["n_accepted"] = int(acc.sum())
        info["accepted_cells"] = int(L[acc].sum())
        sg_ = info.get("seg_group")
        for gi, g in enumerate(info.get("groups", [])):
            m = acc & (sg_ == gi) if sg_ is not None else np.zeros(n, bool)
            g["n_accepted"] = int(m.sum())
            g["est_fmr"] = float(np.sum(lf[m] * L[m]) / n_obs)
        if sg_ is not None:
            ms = acc & (sg_ < 0)
            info["stuck_accepted"] = int(ms.sum())
    return acc


def groups_table(info):
    """compact json-serialisable per-group diagnostics for meta.json (type, buckets, n, delta0, sigma0, pi0, null scale,
    method, n_accepted, estimated FMR)."""
    keys = (
        "type",
        "buckets",
        "n",
        "method",
        "side",
        "delta0",
        "sigma0",
        "pi0",
        "null_scale",
        "n_accepted",
        "est_fmr",
    )
    rows = []
    for g in info.get("groups", []):
        rows.append(
            {k: (float(g[k]) if isinstance(g.get(k), (float, np.floating)) else g.get(k)) for k in keys}
        )
    return rows


"""V38 3.1 N1 (default off: T_NU = None -> every function above runs exactly as in v2). With T_NU = nu in {3, 5, inf}
posterior() calls posterior_t:
 * groups (one posterior call per cell: engine.clean_v2 pools both scoring folds when T_NU is set): the z^blk class
   (level, ramp, gain, stuck, struct, shift) is ONE group over all length buckets, the z^loc segment class (noise) another;
   if either has < 200 segments (and both are non-empty) the two form one group. Spike segments use the cell-level null
   (as in v2, changed to T_nu below), so they do not enter the segment-level fit nor the 200 count.
 * null: Z = delta0 + sigma0 T_nu (nu = inf: normal); the test statistic is |Z| for every type (two-sided types as in v2,
   one-sided types use |Z| per the spec); selection |Z| >= c_j (selection_threshold, unchanged); ramp keeps v2's 2-d
   selection correction (|Z_end| given the projection radius >= c_j; isotropic bivariate T_nu / normal, centre 0, scale
   sigma0), computed as v = S(rho0) / S(r) * int_0^1 (2 / pi) arccos(u / rho(tau)) dtau over the radial survival S.
 * fit: (delta0, sigma0) by matching the 25 / 50 / 75 % quantiles of the selection-adjusted signed PIT
   U_j = P0(Z <= z_j | |Z| >= c_j) to 0.25 / 0.5 / 0.75 (least squares, Nelder-Mead after a sigma grid); with c = 0 this is
   exactly matching the quartiles of Z to those of delta0 + sigma0 T_nu. One-sided members (|Z|, no sign information)
   enter as +|Z| and -|Z| with weight 1/2 each; ramp members as v / 2 or 1 - v / 2 by the sign of Z_end.
 * pi0 = min(1, 0.5 / (q75(U) - q25(U))): Efron central matching on the middle-50 % band (observed band fraction / null
   band mass, the formula of central_match's c0); ~1 whenever the quartile match is exact.
 * lfdr: v_j = P0(|Z| >= |z_j| | |Z| >= c_j); w = Phi^-1(1 - v) (N(0, 1) under the null); KDE + PAVA as _group_lfdr.
 * spike cell null: (delta_c, sigma_c) by matching the quartiles of all observed z_loc cells to delta + sigma T_nu,
   pi0_c = min(1, (n_band / N) / P0(band)); u_j = |Z_j - delta_c sqrt(L)| / (sigma_c sqrt(v_L)) is referred to |T_nu|
   (for L = 2, 3 an approximation: the scaled mean of L T_nu cells has lighter tails, i.e. this is conservative);
   lfdr_j = min(1, (n_obs pi0_c / n_spike) 2 f_nu(u) / f(u)) as in v2.
 * no small-group rule, no N(0, 1) fallback; accept() (sum lfdr L / n_obs <= alpha) unchanged."""
from scipy.special import gammaln, ndtri, stdtr, stdtrit

N1_BLK = ("level", "ramp", "gain", "stuck", "struct", "shift")
N1_LOC = ("noise",)  # spike: cell-level null
Q_MATCH = np.array([0.25, 0.5, 0.75])
_N1_ETA = 0.5 * (np.polynomial.legendre.leggauss(32)[0] + 1.0)
_N1_W = 0.5 * np.polynomial.legendre.leggauss(32)[1]


def parse_nu(x):

    if x is None:
        return None
    if isinstance(x, H1Spec) or (isinstance(x, dict) and "h1" in x):
        return parse_h1(x if isinstance(x, H1Spec) else x["h1"])
    if isinstance(x, str):
        s = x.strip().lower()
        if s in ("", "none", "off", "null"):
            return None
        if s in ("inf", "infinity", "gauss", "normal"):
            return math.inf
        x = float(s)
    x = float(x)
    if not x > 0:
        raise ValueError(f"null_t_nu must be > 0 or inf, got {x}")
    return x


def _t_lcdf(x, nu):
    """log P(T_nu <= x) (nu = inf: standard normal)"""
    x = np.asarray(x, np.float64)
    if not np.isfinite(nu):
        return log_ndtr(x)
    with np.errstate(divide="ignore"):
        return np.log(stdtr(nu, x))


def _t_logpdf(x, nu):
    x = np.asarray(x, np.float64)
    if not np.isfinite(nu):
        return norm.logpdf(x)
    return (
        gammaln(0.5 * (nu + 1))
        - gammaln(0.5 * nu)
        - 0.5 * math.log(nu * math.pi)
        - 0.5 * (nu + 1) * np.log1p(x * x / nu)
    )


def _t_ppf(q, nu):
    q = np.asarray(q, np.float64)
    return ndtri(q) if not np.isfinite(nu) else stdtrit(nu, q)


def _log_absH(x, d0, s0, nu):
    """log P(|d0 + s0 T| >= x), x >= 0"""
    x = np.maximum(np.asarray(x, np.float64), 0.0)
    return np.logaddexp(_t_lcdf(-(x - d0) / s0, nu), _t_lcdf((-x - d0) / s0, nu))


def _ramp_log_v(u, r, nu):
    """log P(|X| >= u | X^2 + Y^2 >= r^2), (X, Y) isotropic bivariate T_nu (nu = inf: iid N(0, 1)); u, r >= 0 standardised.
    v = S(rho0) / S(r) * int_0^1 (2 / pi) arccos(u / rho(S(rho0) tau)) dtau, rho0 = max(u, r), S = radial survival
    ((1 + rho^2 / nu)^(-nu / 2) or exp(-rho^2 / 2)); tau = 1 - eta^2 removes the arccos square-root end point.
    """
    u = np.atleast_1d(np.asarray(u, np.float64))
    r = np.atleast_1d(np.asarray(r, np.float64))
    u, r = np.broadcast_arrays(u, r)
    rho0 = np.maximum(u, r)
    eta = _N1_ETA[None, :]
    tau = 1.0 - eta * eta
    if np.isfinite(nu):
        lratio = -0.5 * nu * (np.log1p(rho0 * rho0 / nu) - np.log1p(r * r / nu))
        rho2 = nu * ((1.0 + rho0[:, None] ** 2 / nu) * tau ** (-2.0 / nu) - 1.0)
    else:
        lratio = -0.5 * (rho0 * rho0 - r * r)
        rho2 = rho0[:, None] ** 2 - 2.0 * np.log(tau)
    with np.errstate(divide="ignore", invalid="ignore"):
        arg = np.clip(u[:, None] / np.sqrt(np.maximum(rho2, 1e-300)), 0.0, 1.0)
    I = np.sum((2.0 / math.pi) * np.arccos(arg) * 2.0 * eta * _N1_W[None, :], 1)
    return np.minimum(lratio + np.log(np.maximum(I, 1e-300)), 0.0)


def _signed_pit(z, c, d0, s0, nu):
    """U = P0(Z <= z | |Z| >= c) under Z = d0 + s0 T_nu (z inside the hole |z| < c: the mass below the hole)"""
    z = np.asarray(z, np.float64)
    c = np.maximum(np.asarray(c, np.float64), 0.0)
    la = _t_lcdf((-c - d0) / s0, nu)  # log P(Z <= -c)
    lb = _t_lcdf(-(c - d0) / s0, nu)  # log P(Z >= c)
    lK = np.logaddexp(la, lb)
    zeta = (z - d0) / s0
    with np.errstate(invalid="ignore", over="ignore"):
        U = np.exp(la - lK)
        U = np.where(z <= -c, np.exp(_t_lcdf(zeta, nu) - lK), U)
        U = np.where(z >= c, 1.0 - np.exp(_t_lcdf(-zeta, nu) - lK), U)
    return np.where(np.isfinite(U), np.clip(U, 0.0, 1.0), 0.5)


def _wquant(x, w, qs):
    o = np.argsort(x, kind="stable")
    cw = np.cumsum(w[o])
    cw = cw / cw[-1]
    i = np.minimum(np.searchsorted(cw, np.asarray(qs) - 1e-12, side="left"), x.size - 1)
    return x[o][i]


def _n1_fit(z, c, kind, nu, max_fit=MAX_FIT_SEGS):
    """(delta0, sigma0, pi0, diag) of one pooled group; kind: 0 two-sided (signed z), 1 one-sided (|z|, folded),
    2 ramp (2-d selection, centre 0). See the N1 notes above."""
    z = np.asarray(z, np.float64)
    c = np.maximum(np.asarray(c, np.float64), 0.0)
    kind = np.asarray(kind, np.int64)
    if z.size > max_fit:
        sel = np.random.default_rng(0).choice(z.size, max_fit, replace=False)
        z, c, kind = z[sel], c[sel], kind[sel]
    k1 = kind == 1
    zz = np.concatenate([np.where(k1, np.abs(z), z), -np.abs(z[k1])])
    cc = np.concatenate([c, c[k1]])
    kk = np.concatenate([kind, kind[k1]])
    ww = np.concatenate([np.where(k1, 0.5, 1.0), np.full(int(k1.sum()), 0.5)])
    m2 = kk == 2
    m01 = ~m2

    def U_of(d0, s0):
        U = np.empty(zz.size)
        if m01.any():
            U[m01] = _signed_pit(zz[m01], cc[m01], d0, s0, nu)
        if m2.any():
            v = np.exp(_ramp_log_v(np.abs(zz[m2]) / s0, cc[m2] / s0, nu))
            U[m2] = np.where(zz[m2] < 0, 0.5 * v, 1.0 - 0.5 * v)
        return U

    def obj(p):
        d0, ls = float(p[0]), float(p[1])
        if not (-9.0 < ls < 11.0) or not np.isfinite(d0):
            return 1e3
        q = _wquant(U_of(d0, math.exp(ls)), ww, Q_MATCH)
        return float(np.sum((q - Q_MATCH) ** 2))

    if zz.size == 0:
        return 0.0, 1.0, 1.0, dict(obj=np.nan, n_fit=0)
    grid = np.log(np.geomspace(0.05, 200.0, 49))
    og = np.array([obj((0.0, g)) for g in grid])
    best = None
    starts = [(0.0, float(grid[int(np.argmin(og))]))]
    two = kk == 0
    if two.any():
        starts.append((float(np.median(zz[two])) * 0.5, starts[0][1]))
    for st in starts:
        r = minimize(
            obj,
            x0=np.array(st),
            method="Nelder-Mead",
            options=dict(
                xatol=1e-4,
                fatol=1e-10,
                maxiter=600,
                initial_simplex=np.array(
                    [st, (st[0] + 0.5 * math.exp(st[1]), st[1]), (st[0], st[1] + 0.3)]
                ),
            ),
        )
        if best is None or r.fun < best.fun:
            best = r
    d0, s0 = float(best.x[0]), float(math.exp(best.x[1]))
    q = _wquant(U_of(d0, s0), ww, Q_MATCH)
    pi0 = float(min(1.0, 0.5 / max(float(q[2] - q[0]), 1e-12)))
    return d0, s0, pi0, dict(obj=float(best.fun), q_U=[float(x) for x in q], n_fit=int(z.size))


def _n1_group_lfdr(Z, c, types, nu):
    """lfdr of one pooled N1 group + diagnostics"""
    Z = np.asarray(Z, np.float64)
    c = np.asarray(c, np.float64)
    n = Z.size
    one = np.isin(types, ONE_SIDED)
    kind = np.where(types == "ramp", 2, np.where(one, 1, 0))
    out = np.ones(n)
    fin = np.isfinite(Z)
    out[np.isposinf(Z)] = 0.0
    out[np.isneginf(Z)] = np.where(one, 1.0, 0.0)[np.isneginf(Z)]
    info = dict(
        n=int(n), side="abs", method="t_quantile", delta0=0.0, sigma0=1.0, pi0=1.0, null_scale=1.0
    )
    if not fin.any():
        info["method"] = "empty"
        return out, info
    zf, cf, kf = Z[fin], np.maximum(np.where(np.isfinite(c[fin]), c[fin], 0.0), 0.0), kind[fin]
    d0, s0, pi0, dg = _n1_fit(zf, cf, kf, nu)
    lv = np.empty(zf.size)
    m2 = kf == 2
    if (~m2).any():
        a = np.abs(zf[~m2])
        lv[~m2] = _log_absH(a, d0, s0, nu) - _log_absH(cf[~m2], d0, s0, nu)
    if m2.any():
        lv[m2] = _ramp_log_v(np.abs(zf[m2]) / s0, cf[m2] / s0, nu)
    n_nan = int(np.sum(~np.isfinite(lv)))
    v = np.where(np.isfinite(lv), np.exp(np.minimum(lv, 0.0)), 1.0)
    w = -norm.ppf(np.clip(v, 1e-300, 1.0 - 1e-15))
    g, f = _kde_grid(w, w.size, reflect=False)
    lf0 = math.log(max(pi0, 1e-12)) + norm.logpdf(g)
    lw = _lfdr_from_grid(g, f, lf0, w, g > 0)
    lw[w <= 0] = 1.0
    out[fin] = lw
    sel = cf > 0
    info.update(
        delta0=float(d0),
        sigma0=float(s0),
        pi0=float(pi0),
        null_scale=float(pi0),
        n_nan_tail=n_nan,
        sel_threshold_median=float(np.median(cf[sel])) if sel.any() else 0.0,
        frac_below_threshold=(
            float(np.mean(np.abs(zf[sel]) < cf[sel] * (1 - 1e-9))) if sel.any() else 0.0
        ),
        **dg,
    )
    return out, info


def spike_cell_null_t(z_loc, obs, nu, seed=0):
    """quartile matching of all observed z_loc cells to delta + sigma T_nu; pi0 = min(1, (n_band / N) / P0(band));
    lag-1 autocorrelation as in v2."""
    z = np.asarray(z_loc, np.float64)
    ok = np.asarray(obs, bool) & np.isfinite(z)
    v = z[ok]
    if v.size > MAX_CELLS:
        v = np.random.default_rng(seed).choice(v, MAX_CELLS, replace=False)
    out = dict(delta0=0.0, sigma0=1.0, c0=1.0, pi0=1.0, n=int(v.size), n_band=0, ok=False)
    if v.size >= 3:
        Q = np.quantile(v, Q_MATCH)
        tq = _t_ppf(Q_MATCH, nu)
        s_st = float((Q[2] - Q[0]) / (tq[2] - tq[0]))
        if not s_st > 0:
            s_st = float(np.std(v)) or 1.0
        d_st = float(Q[1])

        def obj(p):
            s = math.exp(p[1])
            return float(np.sum((np.exp(_t_lcdf((Q - p[0]) / s, nu)) - Q_MATCH) ** 2))

        r = minimize(
            obj,
            x0=np.array([d_st, math.log(s_st)]),
            method="Nelder-Mead",
            options=dict(xatol=1e-8, fatol=1e-14, maxiter=2000),
        )
        d0, s0 = (float(r.x[0]), float(math.exp(r.x[1]))) if np.isfinite(r.fun) else (d_st, s_st)
        nb = int(np.sum((v >= Q[0]) & (v <= Q[2])))
        mass = float(np.exp(_t_lcdf((Q[2] - d0) / s0, nu)) - np.exp(_t_lcdf((Q[0] - d0) / s0, nu)))
        c0 = (nb / v.size) / max(mass, 1e-300)
        out.update(
            delta0=d0,
            sigma0=s0,
            c0=float(c0),
            pi0=float(min(1.0, c0)),
            n_band=nb,
            a=float(Q[0]),
            b=float(Q[2]),
            ok=True,
            obj=float(r.fun),
        )
    out["rho1"] = float(np.clip(_lag1(z, obs), -0.9, 0.9))
    out["n_cells"] = int(ok.sum())
    out["nu"] = float(nu) if np.isfinite(nu) else "inf"
    return out


def posterior_t(segs, z_loc, obs, nu, shift_odds=0.5, odds_mult=None, select_adjust=True):

    nu = parse_nu(nu)
    if isinstance(nu, H1Spec):
        return posterior_h1(
            segs, z_loc, obs, nu, shift_odds=shift_odds, odds_mult=odds_mult, select_adjust=select_adjust
        )
    n = len(segs)
    lfdr = np.ones(n)
    seg_group = np.full(n, -1, np.int64)
    obs = np.asarray(obs, bool)
    n_obs = int(obs.sum())
    types = np.array([sg.type for sg in segs], dtype=object)
    Ls = np.array([seg_len(sg) for sg in segs], np.int64)
    Zs = np.array([float(sg.Z) for sg in segs], np.float64)
    T_total = int(np.asarray(z_loc).shape[0])
    if select_adjust:
        cth = selection_threshold(segs, T_total)
    else:
        cth = np.where(np.isin(types, ONE_SIDED), -np.inf, 0.0) if n else np.zeros(0)
    groups = []
    lfdr[types == "offlevel"] = 0.0
    spike_null = None
    idx_sp = np.flatnonzero(types == "spike")
    if idx_sp.size:
        spike_null = spike_cell_null_t(z_loc, obs, nu)
        d, s, r1, pi0 = spike_null["delta0"], spike_null["sigma0"], spike_null["rho1"], spike_null["pi0"]
        if not pi0 > 0:  # empty centre band (same fallback as spike_cell_null: pi0 = 1)
            pi0 = 1.0
        L = Ls[idx_sp].astype(np.float64)
        vL = np.maximum(0.1, 1.0 + 2.0 * r1 * (L - 1.0) / L)
        Z = Zs[idx_sp]
        u = np.abs(Z - d * np.sqrt(L)) / (s * np.sqrt(vL))
        fin = np.isfinite(u)
        lf = np.where(np.isposinf(np.abs(Z)), 0.0, 1.0)
        scale = n_obs * pi0 / max(idx_sp.size, 1)
        if fin.any():
            g, f = _kde_grid(u[fin], fin.sum(), reflect=True)
            lf0 = math.log(2.0 * scale) + _t_logpdf(g, nu)
            lf[fin] = _lfdr_from_grid(g, f, lf0, u[fin], g >= 0)
        lfdr[idx_sp] = lf
        seg_group[idx_sp] = len(groups)
        groups.append(
            dict(
                type="spike",
                buckets=["1-3"],
                n=int(idx_sp.size),
                method="cells_t",
                side="two",
                delta0=float(d),
                sigma0=float(s),
                pi0=float(pi0),
                null_scale=float(scale),
                rho1=float(r1),
                n_cells=spike_null["n_cells"],
                nu=spike_null["nu"],
            )
        )
    idx_b = np.flatnonzero(np.isin(types, N1_BLK))
    idx_l = np.flatnonzero(np.isin(types, N1_LOC))
    if idx_b.size and idx_l.size and min(idx_b.size, idx_l.size) < MIN_GROUP:
        parts = [("blk+loc", np.sort(np.concatenate([idx_b, idx_l])))]
    else:
        parts = [(nm, ix) for nm, ix in (("blk", idx_b), ("loc", idx_l)) if ix.size]
    for nm, idx in parts:
        lf, gi = _n1_group_lfdr(Zs[idx], cth[idx], types[idx], nu)
        lfdr[idx] = lf
        seg_group[idx] = len(groups)
        gi.update(
            type=nm,
            buckets=["all"],
            types=sorted(set(types[idx].tolist())),
            nu=(float(nu) if np.isfinite(nu) else "inf"),
        )
        groups.append(gi)
    p = 1.0 - lfdr
    mult = _odds_vector(segs, odds_mult)
    mult = mult * np.where(types == "shift", float(shift_odds), 1.0) if n else mult
    adj = (mult != 1.0) & (p > 0) & (p < 1)
    if adj.any():
        o = p[adj] / (1.0 - p[adj]) * mult[adj]
        p[adj] = o / (1.0 + o)
    lfdr = 1.0 - p
    info = dict(
        groups=groups,
        seg_group=seg_group,
        spike_null=spike_null,
        n_obs=n_obs,
        n_segments=n,
        theoretical_all=False,
        t_nu=(float(nu) if np.isfinite(nu) else "inf"),
    )
    return lfdr, p, info


"""V41 4.1 H1 (default off: null_h1 None -> T_NU exactly as before; nothing above changes). Switch: job extra
null_h1 = {"nu": 3 | 5 | "inf" | "cell"} (optional "shrink", default 50). core_v2.branch_kw folds it into
null_t_nu = {"h1": ...}; parse_nu returns an H1Spec; engine.clean_v2 then pools both scoring folds (as N1) and
posterior() calls posterior_h1. Generalises N1 (posterior_t):
 * shape: one T_nu per cell and residual group (groups as N1: the z^blk class and the z^loc segment class, merged when
   one has < 200 segments; spike: the z_loc cell null). nu global (3, 5, inf) or 'cell': per group the nu in
   {3, 5, 10, inf} whose fitted selection-adjusted null makes the ratio of the middle-50 % to the middle-80 % width of
   the signed PIT U closest to 0.5 / 0.8 (with c = 0 this is matching the Z ratio (q75 - q25) / (q90 - q10) to that of
   T_nu); spike cell null and h1_cell_lfdr: the plain ratio of the cells standardised per channel by (median, IQR)
   (one-sided: median |z| / q80 |z|), matched to t_.75 / t_.9 of {3, 5, 10, inf}.
 * scale: (delta0, sigma0) per CHANNEL shrunk toward the cell: x_c = (n_c x^_c + 50 x^_cell) / (n_c + 50), x = delta0,
   sigma0; x^_cell = the N1 fit of the whole group, x^_c the same quartile matching on the channel's members (n_c = its
   segments of the group; channels with n_c < 10 take x^_c = x^_cell: quartiles of < 10 truncated values are not
   estimable, and their weight would be <= 1/6). Spike / cells: closed-form quartile matching per channel
   (delta = median, sigma = IQR / (2 t_.75); one-sided: delta = 0, sigma = median |z| / t_.75), n_c = evaluated cells.
 * prior: pi0 per segment TYPE shrunk toward the cell: pi0_k = min(1, (n_k pi0^_k + 50 pi0^_cell) / (n_k + 50)),
   pi0^ = min(1, 0.5 / (q75(U) - q25(U))) (N1's Efron central matching) on the U of the type's / of all non-spike
   segments of the cell under their channel nulls. lfdr_j = min(1, pi0_k phi(w_j) / f(w_j)) (ratio cap, PAVA as N1),
   f = KDE of the w of the segment's residual group. Spike segments keep the cell-level pi0 of the z_loc null (a share
   of cells, not of candidates, so no type shrinkage applies).
 * truncation correction as N1 (selection_threshold c_j, signed PIT, ramp 2-d selection).
h1_cell_lfdr: the same recipe for an unselected cell-level evidence matrix (the judges' standard lfdr)."""
H1_SHRINK = 50.0
H1_MIN_CH = 10
H1_NU_CAND = (3.0, 5.0, 10.0, math.inf)
H1_RATIO_Q = np.array([0.1, 0.25, 0.75, 0.9])
H1_RATIO_U = 0.5 / 0.8  # (q75 - q25) / (q90 - q10) of U(0, 1)


class H1Spec(dict):
    """parsed null_h1 switch: {'nu': 3.0 / 5.0 / inf / 'cell', 'shrink': 50.0}"""


def parse_h1(x):
    """null_h1 value -> H1Spec or None. x: None | {'nu': 3 | 5 | 'inf' | 'cell', 'shrink': 50} | the nu alone.
    Ablation keys (default = shrink): 'shrink_ch' (channel scales), 'shrink_type' (type priors); 1e15 = component off.
    """
    if x is None or isinstance(x, H1Spec):
        return x
    nu, k = (
        (x.get("nu", 3), float(x.get("shrink", H1_SHRINK))) if isinstance(x, dict) else (x, H1_SHRINK)
    )
    if isinstance(nu, str) and nu.strip().lower() == "cell":
        nu = "cell"
    else:
        nu = parse_nu(nu)
        if nu is None:
            raise ValueError("null_h1 needs nu in {3, 5, 'inf', 'cell'} (use null_h1 = None for off)")
    if not k >= 0:
        raise ValueError(f"null_h1 shrink must be >= 0, got {k}")
    kc = float(x.get("shrink_ch", k)) if isinstance(x, dict) else k
    kt = float(x.get("shrink_type", k)) if isinstance(x, dict) else k
    if not (kc >= 0 and kt >= 0):
        raise ValueError(f"null_h1 shrink_ch / shrink_type must be >= 0, got {kc}, {kt}")
    return H1Spec(nu=nu, shrink=k, shrink_ch=kc, shrink_type=kt)


def _h1_lab(nu):
    return "cell" if nu == "cell" else (float(nu) if np.isfinite(nu) else "inf")


def _h1_expand(z, c, kind):
    """N1's fit population: one-sided members (kind 1) enter as +|z| and -|z| with weight 1/2 each.
    -> zz, cc, kk, ww, src (index of the input member)"""
    z = np.asarray(z, np.float64)
    c = np.maximum(np.asarray(c, np.float64), 0.0)
    kind = np.asarray(kind, np.int64)
    k1 = kind == 1
    i1 = np.flatnonzero(k1)
    zz = np.concatenate([np.where(k1, np.abs(z), z), -np.abs(z[i1])])
    cc = np.concatenate([c, c[i1]])
    kk = np.concatenate([kind, kind[i1]])
    ww = np.concatenate([np.where(k1, 0.5, 1.0), np.full(i1.size, 0.5)])
    src = np.concatenate([np.arange(z.size), i1])
    return zz, cc, kk, ww, src


def _h1_U(zz, cc, kk, d0, s0, nu):
    """selection-adjusted signed PIT of the expanded population (N1's U_of; d0, s0 scalars or per member)"""
    d0 = np.broadcast_to(np.asarray(d0, np.float64), zz.shape)
    s0 = np.broadcast_to(np.asarray(s0, np.float64), zz.shape)
    U = np.empty(zz.size)
    m2 = kk == 2
    m01 = ~m2
    if m01.any():
        U[m01] = _signed_pit(zz[m01], cc[m01], d0[m01], s0[m01], nu)
    if m2.any():
        v = np.exp(_ramp_log_v(np.abs(zz[m2]) / s0[m2], cc[m2] / s0[m2], nu))
        U[m2] = np.where(zz[m2] < 0, 0.5 * v, 1.0 - 0.5 * v)
    return U


def _h1_pi0(U, ww):
    """Efron central matching on U: min(1, 0.5 / (q75 - q25))"""
    if U.size == 0:
        return 1.0
    q = _wquant(U, ww, np.array([0.25, 0.75]))
    return float(min(1.0, 0.5 / max(float(q[1] - q[0]), 1e-12)))


def _h1_fit_local(zz, cc, kk, ww, nu, d_start, s_start):
    """N1's quartile matching on one channel's expanded members, started at the cell fit: sigma grid x [1/4, 4] at
    delta = d_start (ties -> nearest to the start), then Nelder-Mead on (delta, log sigma). -> (delta, sigma, obj)
    """

    def obj(p):
        d0, ls = float(p[0]), float(p[1])
        if not (-9.0 < ls < 11.0) or not np.isfinite(d0):
            return 1e3
        q = _wquant(_h1_U(zz, cc, kk, d0, math.exp(ls), nu), ww, Q_MATCH)
        return float(np.sum((q - Q_MATCH) ** 2))

    l0 = math.log(s_start)
    grid = l0 + np.log(np.geomspace(0.25, 4.0, 17))
    og = np.array([obj((d_start, g)) for g in grid])
    k = int(np.lexsort((np.abs(grid - l0), og))[0])
    st = (float(d_start), float(grid[k]))
    r = minimize(
        obj,
        x0=np.array(st),
        method="Nelder-Mead",
        options=dict(
            xatol=1e-4,
            fatol=1e-10,
            maxiter=400,
            initial_simplex=np.array([st, (st[0] + 0.5 * math.exp(st[1]), st[1]), (st[0], st[1] + 0.3)]),
        ),
    )
    if not (np.isfinite(r.fun) and r.fun <= og[k]):
        return st[0], math.exp(st[1]), float(og[k])
    return float(r.x[0]), float(math.exp(r.x[1])), float(r.fun)


def _h1_pick_nu_seg(z, c, kind):
    """'cell' nu of a segment group: the candidate whose N1 fit gives U the middle-50 / middle-80 width ratio closest
    to 0.625. -> (nu, N1 fit tuple of that nu, {nu: ratio})"""
    zz, cc, kk, ww, _ = _h1_expand(z, c, kind)
    best, rat = None, {}
    for nu in H1_NU_CAND:
        fit = _n1_fit(z, c, kind, nu)
        q = _wquant(_h1_U(zz, cc, kk, fit[0], fit[1], nu), ww, H1_RATIO_Q)
        r = float((q[2] - q[1]) / max(float(q[3] - q[0]), 1e-12))
        rat[str(_h1_lab(nu))] = r
        if best is None or abs(r - H1_RATIO_U) < best[0] - 1e-12:
            best = (abs(r - H1_RATIO_U), nu, fit)
    return best[1], best[2], rat


def _h1_group_fit(z, c, kind, ch, nu_s, K):
    """cell N1 fit + per-channel quartile matching shrunk toward it. -> nu, d_seg (n,), s_seg (n,), diag"""
    rat = None
    if nu_s == "cell":
        nu, fit, rat = _h1_pick_nu_seg(z, c, kind)
    else:
        nu, fit = nu_s, _n1_fit(z, c, kind, nu_s)
    d_cell, s_cell = float(fit[0]), float(fit[1])
    d_seg, s_seg = np.full(z.size, d_cell), np.full(z.size, s_cell)
    s_ch, n_own = {}, 0
    for cu in np.unique(ch):
        m = np.flatnonzero(ch == cu)
        n_c = m.size
        dh, sh = d_cell, s_cell
        if n_c >= H1_MIN_CH:
            zz, cc, kk, ww, _ = _h1_expand(z[m], c[m], kind[m])
            dh, sh, _o = _h1_fit_local(zz, cc, kk, ww, nu, d_cell, s_cell)
            n_own += 1
        d_seg[m] = (n_c * dh + K * d_cell) / (n_c + K)
        s_seg[m] = (n_c * sh + K * s_cell) / (n_c + K)
        s_ch[int(cu)] = float(s_seg[m[0]])
    sv = np.array(list(s_ch.values()))
    diag = dict(
        delta0=d_cell,
        sigma0=s_cell,
        pi0_n1=float(fit[2]),
        obj=float(fit[3].get("obj", np.nan)),
        n_fit=int(fit[3].get("n_fit", z.size)),
        n_ch=len(s_ch),
        n_ch_own=n_own,
        sigma_ch_q=[float(np.min(sv)), float(np.median(sv)), float(np.max(sv))],
    )
    if rat is not None:
        diag["nu_ratio"] = rat
    return nu, d_seg, s_seg, diag


def _h1_loc_scale(x, side, nu, refine=True):
    """quartile matching of unselected values x to delta + sigma T_nu. two: start (median, IQR / (2 t_.75)), refined
    (refine=True) by spike_cell_null_t's least squares on the three quartiles (Nelder-Mead; = the start when the
    quartiles are symmetric); one: (0, median |x| / t_.75) (exact for the symmetrised +-|x|). A zero width (> 50 %
    ties) widens the start to the middle 80 %, 95 %, then RMS, then 1."""
    x = np.asarray(x, np.float64)
    if side == "two":
        q = np.quantile(x, [0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975])
        d = float(q[3])
        for lo, hi, p in ((q[2], q[4], 0.75), (q[1], q[5], 0.9), (q[0], q[6], 0.975)):
            s = float((hi - lo) / (2.0 * _t_ppf(p, nu)))
            if s > 0:
                if refine and q[4] > q[2]:
                    Q = q[2:5]

                    def obj(pp):
                        return float(
                            np.sum((np.exp(_t_lcdf((Q - pp[0]) / math.exp(pp[1]), nu)) - Q_MATCH) ** 2)
                        )

                    r = minimize(
                        obj,
                        x0=np.array([d, math.log(s)]),
                        method="Nelder-Mead",
                        options=dict(xatol=1e-8, fatol=1e-14, maxiter=2000),
                    )
                    if np.isfinite(r.fun) and np.all(np.isfinite(r.x)):
                        return float(r.x[0]), float(math.exp(r.x[1]))
                return d, s
    else:
        d = 0.0
        q = np.quantile(np.abs(x), [0.5, 0.8, 0.95])
        for qa, p in zip(q, (0.75, 0.9, 0.975)):
            s = float(qa / _t_ppf(p, nu))
            if s > 0:
                return d, s
    s = float(np.sqrt(np.mean((x - d) ** 2)))
    return d, (s if s > 0 else 1.0)


def _h1_split(ch):
    """unique channel ids, inverse index, members per channel (index arrays)"""
    uq, inv = np.unique(np.asarray(ch), return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    return uq, inv, np.split(order, np.cumsum(np.bincount(inv, minlength=uq.size))[:-1])


def _h1_pick_nu_cells(x, parts, side):
    """'cell' nu of unselected values: per-channel (median, IQR) standardisation, pooled width ratio vs t_.75 / t_.9"""
    y = np.empty(x.size)
    for m in parts:
        d, s = _h1_loc_scale(x[m], side, math.inf, refine=False)
        y[m] = (x[m] - d) / s if side == "two" else np.abs(x[m]) / s
    if side == "two":
        q = np.quantile(y, H1_RATIO_Q)
        r = float((q[2] - q[1]) / max(float(q[3] - q[0]), 1e-300))
    else:
        q = np.quantile(np.abs(y), [0.5, 0.8])
        r = float(q[0] / max(float(q[1]), 1e-300))
    th = {nu: float(_t_ppf(0.75, nu) / _t_ppf(0.9, nu)) for nu in H1_NU_CAND}
    nu = min(H1_NU_CAND, key=lambda v: abs(r - th[v]))
    return nu, r


def _h1_cell_fit(x, ch, side, nu_s, K):
    """per-channel (delta, sigma) of unselected values x (n,) with channel ids ch (n,), shrunk toward the pooled cell
    fit; -> nu, standardised t (n,), diag"""
    uq, inv, parts = _h1_split(ch)
    r = None
    nu = nu_s
    if nu_s == "cell":
        nu, r = _h1_pick_nu_cells(x, parts, side)
    d_cell, s_cell = _h1_loc_scale(x, side, nu)
    d_u, s_u, n_u = np.empty(uq.size), np.empty(uq.size), np.array([m.size for m in parts], np.float64)
    for i, m in enumerate(parts):
        dh, sh = _h1_loc_scale(x[m], side, nu) if m.size >= H1_MIN_CH else (d_cell, s_cell)
        d_u[i] = (m.size * dh + K * d_cell) / (m.size + K)
        s_u[i] = (m.size * sh + K * s_cell) / (m.size + K)
    t = (x - d_u[inv]) / s_u[inv] if side == "two" else np.abs(x) / s_u[inv]
    diag = dict(
        nu=_h1_lab(nu),
        delta0=float(d_cell),
        sigma0=float(s_cell),
        n_ch=int(uq.size),
        sigma_ch_q=[float(np.min(s_u)), float(np.median(s_u)), float(np.max(s_u))],
    )
    if r is not None:
        diag["nu_ratio"] = r
    return nu, t, (uq, d_u, s_u), diag


def h1_cell_lfdr(z, chan_index=None, side="two", nu=3, shrink=H1_SHRINK, return_info=False):
    """H1 lfdr of an unselected cell-level evidence array (see the module docstring at the top)."""
    z = np.asarray(z, np.float64)
    if chan_index is None:
        assert z.ndim == 2, "chan_index is required unless z is a (T, C) matrix"
        ch = np.broadcast_to(np.arange(z.shape[1]), z.shape)
    else:
        ch = np.asarray(chan_index)
        ch = ch if ch.shape == z.shape else np.broadcast_to(ch, z.shape)
    side = "one" if str(side).lower().startswith("one") else "two"
    nu_s = "cell" if (isinstance(nu, str) and nu.strip().lower() == "cell") else parse_nu(nu)
    if nu_s is None:
        raise ValueError("h1_cell_lfdr: nu must be 3, 5, 'inf', 'cell' or a positive number")
    K = float(shrink)
    out = np.full(z.shape, np.nan)
    fin = np.isfinite(z)
    out[np.isinf(z)] = 0.0
    info = dict(side=side, nu=_h1_lab(nu_s), n=int(fin.sum()), shrink=K, pi0_efron=1.0)
    if fin.sum() < 2:
        out[fin] = 1.0
        ev = ~np.isnan(z)
        pi0 = float(np.mean(out[ev])) if ev.any() else 1.0
        return (out, pi0, info) if return_info else (out, pi0)
    x = z[fin]
    nu_v, t, _sc, dg = _h1_cell_fit(x, ch[fin], side, nu_s, K)
    info.update(dg)
    a = np.abs(t)
    v = np.exp(np.minimum(math.log(2.0) + _t_lcdf(-a, nu_v), 0.0))
    w = -norm.ppf(np.clip(v, 1e-300, 1.0 - 1e-15))
    if side == "two":
        U, ww = np.exp(_t_lcdf(t, nu_v)), np.ones(t.size)
    else:
        U = np.concatenate([np.exp(_t_lcdf(a, nu_v)), np.exp(_t_lcdf(-a, nu_v))])
        ww = np.full(U.size, 0.5)
    pi0e = _h1_pi0(U, ww)
    g, f = _kde_grid(w, w.size, reflect=False)
    lw = _lfdr_from_grid(g, f, math.log(max(pi0e, 1e-12)) + norm.logpdf(g), w, g > 0)
    lw[w <= 0] = 1.0
    out[fin] = lw
    ev = ~np.isnan(z)
    pi0 = float(np.mean(out[ev]))
    info.update(pi0_efron=pi0e, pi0_cell=pi0)
    return (out, pi0, info) if return_info else (out, pi0)


def posterior_h1(segs, z_loc, obs, spec, shift_odds=0.5, odds_mult=None, select_adjust=True):

    spec = parse_h1(spec)
    nu_s, K, Kt = (
        spec["nu"],
        float(spec.get("shrink_ch", spec["shrink"])),
        float(spec.get("shrink_type", spec["shrink"])),
    )
    n = len(segs)
    lfdr = np.ones(n)
    seg_group = np.full(n, -1, np.int64)
    obs = np.asarray(obs, bool)
    n_obs = int(obs.sum())
    types = np.array([sg.type for sg in segs], dtype=object)
    chans = np.array([int(sg.c) for sg in segs], np.int64)
    Ls = np.array([seg_len(sg) for sg in segs], np.int64)
    Zs = np.array([float(sg.Z) for sg in segs], np.float64)
    T_total = int(np.asarray(z_loc).shape[0])
    if select_adjust:
        cth = selection_threshold(segs, T_total)
    else:
        cth = np.where(np.isin(types, ONE_SIDED), -np.inf, 0.0) if n else np.zeros(0)
    groups = []
    lfdr[types == "offlevel"] = 0.0
    spike_null = None
    idx_sp = np.flatnonzero(types == "spike")
    if idx_sp.size:  # spike: per-channel z_loc cell null (shrunk), cell pi0
        zl = np.asarray(z_loc, np.float64)
        ok = obs & np.isfinite(zl)
        nu_c, tc, (uq, d_u, s_u), dg = _h1_cell_fit(zl[ok], np.nonzero(ok)[1], "two", nu_s, K)
        U = np.exp(_t_lcdf(tc, nu_c))
        pi0 = _h1_pi0(U, np.ones(U.size))
        r1 = float(np.clip(_lag1(zl, obs), -0.9, 0.9))
        dmap, smap = np.zeros(zl.shape[1]), np.full(zl.shape[1], float(dg["sigma0"]))
        dmap[:] = dg["delta0"]
        dmap[uq], smap[uq] = d_u, s_u
        spike_null = dict(dg, pi0=float(pi0), rho1=r1, n_cells=int(ok.sum()))
        L = Ls[idx_sp].astype(np.float64)
        vL = np.maximum(0.1, 1.0 + 2.0 * r1 * (L - 1.0) / L)
        Z = Zs[idx_sp]
        cs = chans[idx_sp]
        u = np.abs(Z - dmap[cs] * np.sqrt(L)) / (smap[cs] * np.sqrt(vL))
        fin = np.isfinite(u)
        lf = np.where(np.isposinf(np.abs(Z)), 0.0, 1.0)
        scale = n_obs * pi0 / max(idx_sp.size, 1)
        if fin.any():
            g, f = _kde_grid(u[fin], fin.sum(), reflect=True)
            lf0 = math.log(2.0 * scale) + _t_logpdf(g, nu_c)
            lf[fin] = _lfdr_from_grid(g, f, lf0, u[fin], g >= 0)
        lfdr[idx_sp] = lf
        seg_group[idx_sp] = len(groups)
        groups.append(
            dict(
                type="spike",
                buckets=["1-3"],
                n=int(idx_sp.size),
                method="h1_cells",
                side="two",
                delta0=float(dg["delta0"]),
                sigma0=float(dg["sigma0"]),
                pi0=float(pi0),
                null_scale=float(scale),
                rho1=r1,
                n_cells=int(ok.sum()),
                nu=dg["nu"],
                sigma_ch_q=dg["sigma_ch_q"],
                **({"nu_ratio": dg["nu_ratio"]} if "nu_ratio" in dg else {}),
            )
        )
    idx_b = np.flatnonzero(np.isin(types, N1_BLK))
    idx_l = np.flatnonzero(np.isin(types, N1_LOC))
    if idx_b.size and idx_l.size and min(idx_b.size, idx_l.size) < MIN_GROUP:
        parts = [("blk+loc", np.sort(np.concatenate([idx_b, idx_l])))]
    else:
        parts = [(nm, ix) for nm, ix in (("blk", idx_b), ("loc", idx_l)) if ix.size]
    st = []
    for nm, idx in parts:  # per group: cell + per-channel nulls, v, w, U
        Zg, tg = Zs[idx], types[idx]
        one = np.isin(tg, ONE_SIDED)
        kind = np.where(tg == "ramp", 2, np.where(one, 1, 0))
        lf_g = np.ones(idx.size)
        lf_g[np.isposinf(Zg)] = 0.0
        lf_g[np.isneginf(Zg)] = np.where(one, 1.0, 0.0)[np.isneginf(Zg)]
        fin = np.isfinite(Zg)
        if not fin.any():
            lfdr[idx] = lf_g
            seg_group[idx] = len(groups)
            groups.append(dict(type=nm, buckets=["all"], n=int(idx.size), method="empty"))
            continue
        cg = cth[idx][fin]
        zf, cf, kf, tf = Zg[fin], np.maximum(np.where(np.isfinite(cg), cg, 0.0), 0.0), kind[fin], tg[fin]
        nu, d_seg, s_seg, dg = _h1_group_fit(zf, cf, kf, chans[idx][fin], nu_s, K)
        lv = np.empty(zf.size)
        m2 = kf == 2
        if (~m2).any():
            lv[~m2] = _log_absH(np.abs(zf[~m2]), d_seg[~m2], s_seg[~m2], nu) - _log_absH(
                cf[~m2], d_seg[~m2], s_seg[~m2], nu
            )
        if m2.any():
            lv[m2] = _ramp_log_v(np.abs(zf[m2]) / s_seg[m2], cf[m2] / s_seg[m2], nu)
        n_nan = int(np.sum(~np.isfinite(lv)))
        v = np.where(np.isfinite(lv), np.exp(np.minimum(lv, 0.0)), 1.0)
        w = -norm.ppf(np.clip(v, 1e-300, 1.0 - 1e-15))
        zz, cc, kk, ww, src = _h1_expand(zf, cf, kf)
        U = _h1_U(zz, cc, kk, d_seg[src], s_seg[src], nu)
        sel = cf > 0
        dg.update(
            n_nan_tail=n_nan,
            sel_threshold_median=float(np.median(cf[sel])) if sel.any() else 0.0,
            frac_below_threshold=(
                float(np.mean(np.abs(zf[sel]) < cf[sel] * (1 - 1e-9))) if sel.any() else 0.0
            ),
        )
        st.append(
            dict(nm=nm, idx=idx, fin=fin, lf=lf_g, w=w, U=U, ww=ww, tU=tf[src], tf=tf, nu=nu, dg=dg)
        )
    pi0_type, n_type, pi0_cell = {}, {}, 1.0
    if st:  # pi0 per type shrunk toward the cell (all non-spike segments)
        U_all = np.concatenate([s["U"] for s in st])
        w_all = np.concatenate([s["ww"] for s in st])
        t_all = np.concatenate([s["tU"] for s in st])
        tf_all = np.concatenate([s["tf"] for s in st])
        pi0_cell = _h1_pi0(U_all, w_all)
        for k in sorted(set(tf_all.tolist())):
            n_k = int(np.sum(tf_all == k))
            m = t_all == k
            pk = _h1_pi0(U_all[m], w_all[m])
            n_type[k] = n_k
            pi0_type[k] = float(min(1.0, (n_k * pk + Kt * pi0_cell) / (n_k + Kt)))
    for s in st:
        g, f = _kde_grid(s["w"], s["w"].size, reflect=False)
        lw = np.ones(s["w"].size)
        for k in sorted(set(s["tf"].tolist())):
            mk = s["tf"] == k
            lw[mk] = _lfdr_from_grid(
                g, f, math.log(max(pi0_type[k], 1e-12)) + norm.logpdf(g), s["w"][mk], g > 0
            )
        lw[s["w"] <= 0] = 1.0
        s["lf"][s["fin"]] = lw
        lfdr[s["idx"]] = s["lf"]
        seg_group[s["idx"]] = len(groups)
        tg = sorted(set(s["tf"].tolist()))
        groups.append(
            dict(
                s["dg"],
                type=s["nm"],
                buckets=["all"],
                types=sorted(set(types[s["idx"]].tolist())),
                n=int(s["idx"].size),
                side="abs",
                method="h1",
                nu=_h1_lab(s["nu"]),
                nu_mode=_h1_lab(nu_s),
                pi0=float(pi0_cell),
                null_scale=float(pi0_cell),
                pi0_type={k: pi0_type[k] for k in tg},
                n_type={k: n_type[k] for k in tg},
            )
        )
    p = 1.0 - lfdr
    mult = _odds_vector(segs, odds_mult)
    mult = mult * np.where(types == "shift", float(shift_odds), 1.0) if n else mult
    adj = (mult != 1.0) & (p > 0) & (p < 1)
    if adj.any():
        o = p[adj] / (1.0 - p[adj]) * mult[adj]
        p[adj] = o / (1.0 + o)
    lfdr = 1.0 - p
    info = dict(
        groups=groups,
        seg_group=seg_group,
        spike_null=spike_null,
        n_obs=n_obs,
        n_segments=n,
        theoretical_all=False,
        t_nu=_h1_lab(nu_s),
        h1=dict(
            nu=_h1_lab(nu_s), shrink_ch=K, shrink_type=Kt, pi0_cell=float(pi0_cell), pi0_type=pi0_type
        ),
    )
    return lfdr, p, info
