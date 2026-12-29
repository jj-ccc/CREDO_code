import hashlib, json
from dataclasses import dataclass, field
import numpy as np

N_PER = 20
SPEC = {
    "spike": dict(amp=(3, 6), unit="d", lens=((1, 3),)),
    "level": dict(amp=(0.5, 1, 2, 4), unit="c", lens=(32, 128, 512)),
    "ramp": dict(amp=(0.5, 1, 2, 4), unit="c", lens=(64, 256, 1024)),
    "noise": dict(amp=(0.5, 1, 2), unit="d", lens=(64, 256)),
    "stuck": dict(amp=(None,), unit=None, lens=(16, 64, 256)),
    "splice": dict(amp=(None,), unit=None, lens=(32, 128)),
    "shift": dict(amp=(2, 4, 8, 16, 32), unit="lag", lens=(64, 256)),
    "hole": dict(amp=(None,), unit=None, lens=((1, 3), (4, 15), (16, 63), (64, 256))),
}


@dataclass
class Fault:
    kind: str
    c: int
    s: int
    e: int  # exclusive
    amp: float = 0.0  # signed amplitude (values) / signed lag (shift) / 0
    src: int = -1  # splice source start
    seed: int = 0
    meta: dict = field(default_factory=dict)


def _rng(rel, kind, c):
    return np.random.default_rng(int(hashlib.sha256(f"{rel}|{kind}|{c}".encode()).hexdigest()[:15], 16))


def accepted_from_segments(path, T, C):
    """bool (T, C): cells inside accepted segments / rows of a Part C segments json (e.g. the v5 fwide run of the cell)."""
    acc = np.zeros((T, C), bool)
    try:
        segs = json.load(open(path))
    except Exception:
        return acc
    for s in segs if isinstance(segs, list) else segs.get("segments", []):
        if s.get("accepted"):
            c = s.get("c")
            a, b = int(s["s"]), int(s["e"])
            if c is None or c == -1:
                acc[a:b, :] = True
            else:
                acc[a:b, int(c)] = True
    return acc


def trusted_mask(x, pi, accepted, lfdr_j3=None, M1=None, pi_min=0.9, j3_lfdr=0.5, guard=8):
    x = np.asarray(x, float)
    T, C = x.shape
    tr = np.isfinite(x) & (np.asarray(pi) >= pi_min) & ~np.asarray(accepted, bool)
    if M1 is not None:
        tr &= ~np.asarray(M1, bool)
    if lfdr_j3 is not None:
        hit = np.nan_to_num(np.asarray(lfdr_j3, float), nan=1.0) < j3_lfdr
        if hit.any():
            k = np.ones(2 * guard + 1)
            near = np.stack([np.convolve(hit[:, c].astype(float), k, "same") > 0 for c in range(C)], 1)
            tr &= ~near
    return tr


def scales(x, tr):
    """(sigma_c, sigma_d) per channel from trusted cells / trusted consecutive pairs (robust, 1.4826 MAD)."""
    x = np.asarray(x, float)
    C = x.shape[1]
    sc, sd = np.full(C, np.nan), np.full(C, np.nan)
    for c in range(C):
        v = x[tr[:, c], c]
        if v.size > 8:
            sc[c] = 1.4826 * np.median(np.abs(v - np.median(v)))
        pair = tr[1:, c] & tr[:-1, c]
        d = np.diff(x[:, c])[pair]
        if d.size > 8:
            sd[c] = 1.4826 * np.median(np.abs(d - np.median(d)))
    sc = np.where(sc > 0, sc, np.nanstd(x, 0))
    sd = np.where(sd > 0, sd, sc / 10)
    return sc, sd


def _runs(m):
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    s = np.flatnonzero(d == 1)
    e = np.flatnonzero(d == -1)
    return list(zip(s, e))


def plan(x, tr, kind, rel, channels=None, n_per=N_PER):
    """Faults of one type for every (or the listed) channel: lengths / amplitudes cycled over the §0.4 grid, positions
    drawn inside trusted runs (the whole segment trusted; shift / splice sources also trusted)."""
    x = np.asarray(x, float)
    T, C = x.shape
    sp = SPEC[kind]
    sc, sd = scales(x, tr)
    out = []
    for c in range(C) if channels is None else channels:
        rng = _rng(rel, kind, c)
        runs = _runs(tr[:, c])
        unit = sc[c] if sp["unit"] == "c" else sd[c]
        combos = [(L, a) for L in sp["lens"] for a in sp["amp"]]
        n = max(n_per, len(combos))
        k = 0
        for i in range(n * 6):  # several attempts per wanted fault; a length that does not fit
            if k >= n:  # in any trusted run is skipped (next grid point), not retried
                break
            L, a = combos[i % len(combos)]
            L = int(rng.integers(L[0], L[1] + 1)) if isinstance(L, tuple) else int(L)
            L = min(L, max(1, T // 10))
            lag = int(a) * (1 if rng.random() < 0.5 else -1) if kind == "shift" else 0
            need = L + abs(lag)
            ok = [(s, e) for s, e in runs if e - s >= need]
            if not ok:
                continue
            s0, e0 = ok[int(rng.integers(len(ok)))]
            s = int(rng.integers(s0 + max(0, -lag), e0 - L - max(0, lag) + 1))
            f = Fault(kind, c, s, s + L, seed=i)
            if kind in ("spike", "level", "ramp", "noise"):
                f.amp = float(a) * float(unit) * (1 if rng.random() < 0.5 else -1)
            elif kind == "shift":
                f.amp = float(lag)
            elif kind == "splice":
                src = []  # trusted source windows away from the target (same run allowed)
                for ss, ee in runs:
                    for a_, b_ in ((ss, min(ee, s - L) - L), (max(ss, s + 2 * L), ee - L)):
                        if b_ >= a_:
                            src.append((a_, b_))
                if not src:
                    continue
                a_, b_ = src[int(rng.integers(len(src)))]
                f.src = int(rng.integers(a_, b_ + 1))
                f.meta["aligned"] = bool(k % 2 == 0)  # PATCH 1 §3: half end-point aligned, half not
            out.append(f)
            k += 1
    return out


def batches(F, gap=8):
    """greedy groups of non-overlapping faults (per channel, with a gap) to apply together"""
    left = sorted(F, key=lambda f: (f.c, f.s))
    out = []
    while left:
        cur, rest, end = [], [], {}
        for f in left:
            if f.s >= end.get(f.c, -(10**9)) + gap and (f.kind != "splice" or True):
                cur.append(f)
                end[f.c] = f.e + abs(int(f.amp)) if f.kind == "shift" else f.e
            else:
                rest.append(f)
        out.append(cur)
        left = rest
    return out


def apply(x, F, rel="", sd=None):
    """faulted copy of x (holes -> NaN) and the bool mask of seeded cells"""
    x = np.asarray(x, float)
    y = x.copy()
    where = np.zeros(x.shape, bool)
    for f in F:
        c, s, e = f.c, f.s, f.e
        L = e - s
        if f.kind == "spike" or f.kind == "level":
            y[s:e, c] += f.amp
        elif f.kind == "ramp":
            y[s:e, c] += f.amp * (np.arange(1, L + 1) / L)
        elif f.kind == "noise":
            y[s:e, c] += abs(f.amp) * _rng(rel, "noise_draw", f.seed * 1000 + c).standard_normal(L)
        elif f.kind == "stuck":
            y[s:e, c] = x[s, c]
        elif f.kind == "splice":
            seg = x[f.src : f.src + L, c].copy()
            if f.meta.get("aligned") and L > 1:  # linear correction: both ends equal the original values
                seg += (
                    x[s, c]
                    - seg[0]
                    + (np.arange(L) / (L - 1)) * ((x[e - 1, c] - seg[-1]) - (x[s, c] - seg[0]))
                )
            y[s:e, c] = seg
        elif f.kind == "shift":
            lag = int(f.amp)
            y[s:e, c] = x[s + lag : e + lag, c]
        elif f.kind == "hole":
            y[s:e, c] = np.nan
        where[s:e, c] = True
    return y, where


def gain(x, xf, y, where):
    """1 - RMSE(y - x) / RMSE(xf - x) on the seeded cells (holes: RMSE(y - x) / sd of x there, reported as -relative error)"""
    w = where & np.isfinite(x)
    if not w.any():
        return np.nan
    num = np.sqrt(np.nanmean((np.asarray(y)[w] - x[w]) ** 2))
    den_v = np.asarray(xf)[w] - x[w]
    if np.isnan(den_v).all():  # holes: no faulted value
        return float(-num / (np.nanstd(x[w]) + 1e-12))
    den = np.sqrt(np.nanmean(den_v**2))
    return float(1 - num / den) if den > 0 else np.nan


def false_change(x, y, region, tol=1e-9):
    """share of region cells where the output differs from the input"""
    r = region & np.isfinite(x)
    if not r.any():
        return 0.0
    return float(np.mean(np.abs(np.asarray(y)[r] - x[r]) > tol * (1 + np.abs(x[r]))))


def central_null(scores, lo=0.25, hi=0.75):
    """Efron central matching, robust form: the null N(mu0, sigma0) is matched to the CENTRAL part of the score
    distribution (median, IQR / 1.349 of the [lo, hi] quantile range); pi0 = share of scores inside the central interval
    divided by the null mass of that interval (capped at 1)."""
    z = np.asarray(scores, float)
    z = z[np.isfinite(z)]
    if z.size < 10:
        return dict(mu0=np.nan, sigma0=np.nan, pi0=1.0, n=int(z.size))
    from scipy.stats import norm

    a, m, b = np.quantile(z, [lo, 0.5, hi])
    sd = (b - a) / (norm.ppf(hi) - norm.ppf(lo)) if b > a else max(np.std(z), 1e-12)
    inside = np.mean((z >= a) & (z <= b))
    mass = norm.cdf(b, m, sd) - norm.cdf(a, m, sd)
    return dict(
        mu0=float(m), sigma0=float(sd), pi0=float(min(1.0, inside / max(mass, 1e-12))), n=int(z.size)
    )


def _mixture_density(z, grid, bins=60, deg=7):
    """Lindsey's method: Poisson regression of histogram counts on a degree-deg polynomial (iteratively reweighted LS)"""
    h, edges = np.histogram(z, bins=bins)
    mid = (edges[:-1] + edges[1:]) / 2
    w = edges[1] - edges[0]
    sc = (mid - mid.mean()) / (mid.std() + 1e-12)
    X = np.vander(sc, deg + 1)
    beta = np.zeros(deg + 1)
    beta[-1] = np.log(max(h.mean(), 1e-3))
    for _ in range(30):
        eta = np.clip(X @ beta, -50, 50)
        mu = np.exp(eta)
        W = mu
        zt = eta + (h - mu) / np.maximum(mu, 1e-9)
        beta = np.linalg.lstsq(X * np.sqrt(W)[:, None], zt * np.sqrt(W), rcond=None)[0]
    g = (np.asarray(grid, float) - mid.mean()) / (mid.std() + 1e-12)
    return np.exp(np.clip(np.vander(g, deg + 1) @ beta, -50, 50)) / (z.size * w)


def lfdr(scores, nl, eval_at=None):
    """local fdr = pi0 f0(s) / f(s) at eval_at (default: the scores themselves), clipped to [0, 1]"""
    from scipy.stats import norm

    z = np.asarray(scores, float)
    z = z[np.isfinite(z)]
    t = z if eval_at is None else np.asarray(eval_at, float)
    if z.size < 10 or not np.isfinite(nl.get("sigma0", np.nan)):
        return np.ones_like(t, dtype=float)
    f = _mixture_density(z, t)
    f0 = norm.pdf(t, nl["mu0"], nl["sigma0"])
    return np.clip(nl["pi0"] * f0 / np.maximum(f, 1e-300), 0.0, 1.0)


def lfdr_threshold(scores, nl, alpha):
    """smallest score s* above the null centre such that lfdr <= alpha for every candidate score >= s* (upper tail);
    inf when no candidate qualifies"""
    z = np.sort(np.asarray(scores, float)[np.isfinite(scores)])
    if z.size < 10:
        return float("inf")
    up = z[z > nl["mu0"]]
    if not up.size:
        return float("inf")
    lf = lfdr(z, nl, up)
    bad = np.flatnonzero(lf > alpha)
    if bad.size == 0:
        return float(up[0])
    k = bad[-1] + 1
    return float(up[k]) if k < up.size else float("inf")


def self_verifiable(seeded, natural, q=0.95, frac=0.8):
    """PATCH 2: >= frac of the seeded (2 sigma_c) fault scores exceed the q-quantile of the natural candidate scores"""
    s = np.asarray(seeded, float)
    s = s[np.isfinite(s)]
    n = np.asarray(natural, float)
    n = n[np.isfinite(n)]
    if s.size == 0:
        return False
    if n.size == 0:
        return True
    return bool(np.mean(s > np.quantile(n, q)) >= frac)
