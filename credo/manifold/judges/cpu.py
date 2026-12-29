import os
import sys

if __name__ == "__main__":
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(_k, "4")

import argparse
import fcntl
import json
import math
import time
import traceback
import zlib

import numpy as np
from scipy.special import ndtri_exp

VERSION = "credo"
NU = 3.0  # T_nu shape (frozen v3 null_t_nu)
SHRINK = 50.0  # per-channel -> cell shrinkage pseudo count (H1)
Q_TWO = (0.25, 0.50, 0.75)
Q_ONE = (0.15, 0.40, 0.65)
Z_BAND = 2.5758293035489004  # Phi^-1(0.995)
LFDR_THR = 0.5
STUCK_MIN = 8
ROW_CLIP = 10.0
ROW_MAX = 3
OOB_Z = 1.6448536269514722  # [q05, q95] edge in band-z units (z = (x - q50) / ((q95 - q05) / 3.29))
PROBE_Z = 4.0
ROW_J1 = "loc"  # J1 evidence in the row statistic: 'loc' |z_loc|, 'blk', 'mean', 'max' (set on dev)
NU_JUDGE = {
    "J2": "auto",
    "J5": 3.0,
    "J6": 3.0,
    "row": 3.0,
}  # null shape per judge (dev calibration, see notes)
NU_GRID = (1.0, 2.0, 3.0, 5.0, 10.0, math.inf)  # 'auto' candidates (H1 grid + 1, 2 for heavy tails)
USE_H1 = True
ROW_LOG = True  # J4 null fitted on log(row_stat) (the clipped-|z| row mean is right-skewed)
ROW_MINCOV = {
    "J3": 0.5
}  # J4: a judge's row mean only where it covers >= this share of the observed channels
MODE_TOL = 0.05  # J6 mode guard: runs within +-max(1, 5 % L) of the run's length
JID = {"J2": 2, "J5": 5, "J6": 6}
SIDE = {"J2": "two", "J5": "one", "J6": "one"}
CPU_KEYS = (
    "z_J2",
    "lfdr_J2",
    "pi0_J2",
    "side_J2",
    "z_J5",
    "lfdr_J5",
    "pi0_J5",
    "side_J5",
    "z_J6",
    "lfdr_J6",
    "pi0_J6",
    "side_J6",
    "runs",
    "row_stat",
    "row_lfdr",
    "row_segs",
    "z_J1loc",
    "z_J1blk",
    "row_stat_J2",
    "row_lfdr_J2",
)


# ------------------------------------------------------------------------------------------------------- lfdr (H1)
def _null():
    from ..part_c2 import null as N

    return N


def _fit_quant(v, side, nu):
    """(delta, sigma) of delta + sigma T_nu by least-squares quantile matching; side 'one': |T_nu|, delta = 0"""
    N = _null()
    if v.size < 10:
        return np.nan, np.nan
    if side == "one":
        p = np.asarray(Q_ONE)
        q = np.quantile(v, p)
        a = N._t_ppf(0.5 + 0.5 * p, nu)
        return 0.0, float(q @ a / (a @ a))
    p = np.asarray(Q_TWO if side == "two" else Q_ONE)
    q = np.quantile(v, p)
    a = N._t_ppf(p, nu)
    am, qm = a.mean(), q.mean()
    s = float(((a - am) @ (q - qm)) / ((a - am) @ (a - am)))
    return float(qm - s * am), s


def _fallback_scale(v):
    if v.size == 0:
        return 1.0
    dev = np.abs(v - np.median(v))
    s = 1.4826 * float(np.median(dev))
    if not s > 0:
        s = 1.4826 * float(dev.mean())
    return s if s > 0 else 1.0


def _standardize(V, fit, side, nu, shrink):
    """per-channel quantile-matched (delta_c, sigma_c), shrunk to the cell fit -> U = (V - delta_c) / sigma_c"""
    N = _null()
    C = V.shape[1]
    d_all, s_all = _fit_quant(V[fit], side, nu)
    if not (np.isfinite(s_all) and s_all > 0):
        d_all = 0.0 if side == "one" else float(np.median(V[fit]))
        s_all = (
            _fallback_scale(V[fit])
            if side != "one"
            else max(float(np.median(V[fit])), 1e-12) / float(N._t_ppf(0.75, nu))
        )
    dc, sc, n_deg = np.full(C, d_all), np.full(C, s_all), 0
    for c in range(C):
        v = V[fit[:, c], c]
        d, s = _fit_quant(v, side, nu)
        if np.isfinite(s) and s > 0:
            n = float(v.size)
            dc[c] = (n * d + shrink * d_all) / (n + shrink)
            sc[c] = (n * s + shrink * s_all) / (n + shrink)
        else:
            n_deg += 1
    return (V - dc[None, :]) / sc[None, :], d_all, s_all, dc, sc, n_deg


def tail_ratio(u, side):
    """H1 per-cell nu: middle-80 % over middle-50 % quantile range of the standardised values (folded: q80 / q50 of |u|;
    upper: lower half only, (q50 - q10) / (q50 - q25), robust to the upper-tail evidence)"""
    if side in ("one", "two"):
        a = np.abs(u)
        a = a[a > 0] if side == "one" else a
        q5, q8 = np.quantile(a, [0.5, 0.8])
        return float(q8 / q5) if q5 > 0 else float("nan")
    q1, q2, q5 = np.quantile(u, [0.1, 0.25, 0.5])
    return float((q5 - q1) / (q5 - q2)) if q5 > q2 else float("nan")


def pick_nu(r):
    """closest of NU_GRID by the t_nu ratio t^-1(0.9) / t^-1(0.75) (3: 2.141, 5: 2.031, 10: 1.961, inf: 1.900)"""
    N = _null()
    if not np.isfinite(r):
        return NU
    ref = [float(N._t_ppf(0.9, v) / N._t_ppf(0.75, v)) for v in NU_GRID]
    return NU_GRID[int(np.argmin([abs(r - x) for x in ref]))]


def cell_lfdr(z, side, nu=None, atom=None, shrink=SHRINK):
    """H1-recipe lfdr of a cell-level statistic (see the module notes). z: (T, C) or (T,), NaN = not evaluated, +-inf
    allowed; side 'two' (signed, |u|), 'one' (uses |z|), 'upper' (signed, only the upper tail is evidence); atom: bool
    like z, evaluated cells with no evidence (lfdr = 1; excluded from the fit, counted in N); nu: None = NU (3),
    'auto' = per-cell estimate (tail_ratio after a nu = 3 standardisation, closest of NU_GRID), or a number.
    -> (lfdr float64 like z, info dict with pi0 = mean lfdr over evaluated cells, nu used)"""
    N = _null()
    nu = NU if nu is None else nu
    z = np.asarray(z, np.float64)
    one_d = z.ndim == 1
    Z = z[:, None] if one_d else z
    T, C = Z.shape
    ev = ~np.isnan(Z)
    at = np.zeros_like(ev) if atom is None else (np.asarray(atom, bool).reshape(T, C) & ev)
    fit = ev & np.isfinite(Z) & ~at
    n_ev = int(ev.sum())
    lf = np.full((T, C), np.nan)
    info = dict(side=side, n_eval=n_ev, n_atom=int(at.sum()), n_fit=int(fit.sum()), impl="cpu.cell_lfdr")
    V = np.abs(Z) if side == "one" else Z
    if fit.sum() < 10:
        lf[ev] = 1.0
        lf[ev & np.isposinf(V)] = 0.0
        info.update(pi0=1.0 if n_ev else float("nan"), c0=1.0, degenerate=True, nu=None)
        return (lf[:, 0] if one_d else lf), info
    if isinstance(nu, str) and nu == "auto":
        U0 = _standardize(V, fit, side, NU, shrink)[0]
        r = tail_ratio(U0[fit], side)
        nu = pick_nu(r)
        info["tail_ratio"] = round(r, 4) if np.isfinite(r) else None
    nu = float(nu)
    info["nu"] = nu if np.isfinite(nu) else "inf"
    U, d_all, s_all, dc, sc, n_deg = _standardize(V, fit, side, nu, shrink)
    folded = side in ("one", "two")
    W = np.abs(U) if folded else U
    w = W[fit]
    lcdf = lambda x: np.exp(N._t_lcdf(x, nu))
    if folded:
        b = float(np.quantile(w, 0.5))
        mass = 2.0 * float(lcdf(b)) - 1.0
        nb = int(np.sum(w <= b))
    else:
        a, b = np.quantile(w, [Q_ONE[0], Q_ONE[2]])
        mass = float(lcdf(b) - lcdf(a))
        nb = int(np.sum((w >= a) & (w <= b)))
    c0 = (nb / max(n_ev, 1)) / max(mass, 1e-300)
    g, f = N._kde_grid(w, n_ev, reflect=folded)
    lf0 = math.log(max(c0, 1e-300)) + (math.log(2.0) if folded else 0.0) + N._t_logpdf(g, nu)
    out = N._lfdr_from_grid(g, f, lf0, w, (g >= 0) if folded else (g > 0))
    if not folded:
        out[w <= 0] = 1.0
    lf[fit] = out
    lf[at] = 1.0
    inf = ev & np.isinf(V)
    if inf.any():
        lf[inf & (V > 0)] = 0.0
        lf[inf & (V < 0)] = 0.0 if side == "two" else 1.0
    info.update(
        pi0=float(np.mean(lf[ev])),
        c0=float(c0),
        delta_cell=float(d_all),
        sigma_cell=float(s_all),
        n_degenerate_channels=int(n_deg),
        delta_c=[round(float(x), 5) for x in dc],
        sigma_c=[round(float(x), 5) for x in sc],
    )
    return (lf[:, 0] if one_d else lf), info


def judge_lfdr(z, side, nu, atom=None):
    """lfdr of a J2 / J5 / J6 statistic: part_c2.null.h1_cell_lfdr (the H1 agent's implementation of the recipe) when
    present and USE_H1, else cell_lfdr. Atoms are passed as NaN and get lfdr = 1 afterwards; pi0 = mean lfdr over the
    evaluated cells (atoms included). nu 'auto': tail_ratio / pick_nu here, the picked nu passed on."""
    N = _null()
    h1 = getattr(N, "h1_cell_lfdr", None) if USE_H1 else None
    if h1 is None:
        lf, info = cell_lfdr(z, side, nu=nu, atom=atom)
        info["impl"] = "cpu.cell_lfdr"
        return lf, info
    z = np.asarray(z, np.float64)
    ev = ~np.isnan(z)
    at = np.zeros_like(ev) if atom is None else (np.asarray(atom, bool) & ev)
    zz = np.where(at, np.nan, z)
    info = dict(side=side, impl="part_c2.null.h1_cell_lfdr", n_eval=int(ev.sum()), n_atom=int(at.sum()))
    if isinstance(nu, str) and nu == "auto":
        fit = np.isfinite(zz)
        if fit.sum() >= 10:
            V = np.abs(zz) if side == "one" else zz
            r = tail_ratio(_standardize(V, fit, side, NU, SHRINK)[0][fit], side)
            nu = pick_nu(r)
            info["tail_ratio"] = round(r, 4) if np.isfinite(r) else None
        else:
            nu = NU
    nu = float(nu)
    lf, _, hi = h1(zz, side=side, nu=(nu if np.isfinite(nu) else "inf"), shrink=SHRINK, return_info=True)
    lf = np.asarray(lf, np.float64)
    lf[at] = 1.0
    info.update(
        nu=(nu if np.isfinite(nu) else "inf"),
        pi0=float(np.mean(lf[ev])) if ev.any() else float("nan"),
        h1_info={
            k: v
            for k, v in hi.items()
            if k
            in (
                "nu",
                "n",
                "shrink",
                "pi0_efron",
                "pi0_cell",
                "delta0",
                "sigma0",
                "n_ch",
                "sigma_ch_q",
                "nu_ratio",
            )
        },
    )
    return lf, info


# ------------------------------------------------------------------------------------------------------------ judges
def rpca_sparse_signed(D_raw, lam_mult=1.0, window=24, k=3.0, block=8192, **_):
    """prep.rpca_sparse with the window average of the signed S (same algorithm and building blocks)"""
    from .. import rpca_ref as LW

    D = np.asarray(D_raw, float)
    T, F = D.shape
    med = np.nanmedian(D, 0)
    sc = np.array([LW.robust_scale(D[:, c]) for c in range(F)])
    Z = (D - med) / sc
    w = int(min(window, max(2, T // 4)))
    Ss = np.zeros((T, F))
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
        np.add.at(Ss[a:b], idx.reshape(-1), S.reshape(rows, F, w).transpose(0, 2, 1).reshape(-1, F))
        np.add.at(cnt[a:b], idx.reshape(-1), 1)
    return Ss / np.maximum(cnt, 1)


def judge_j2(X_raw, obs, rp):
    from ..part_a.probes import robust_z

    S = rpca_sparse_signed(X_raw, **rp)
    z = robust_z(S, obs)
    atom = obs & (S == 0)
    lf, info = judge_lfdr(z, "two", NU_JUDGE["J2"], atom=atom)
    info["S_zero_frac"] = float(atom.sum() / max(obs.sum(), 1))
    return z, lf, info


def _band_z(d):
    """|d - m| / h with the 0.5 / 99.5 % band of d mapped to |z| <= 2.576 (NaN kept)"""
    v = d[np.isfinite(d)]
    if v.size < 4:
        return np.full_like(d, np.nan), dict(lo=None, hi=None, h=None)
    lo, hi = np.quantile(v, [0.005, 0.995])
    if not hi - lo > 1e-12 * max(1.0, abs(hi)):
        nz = v[v != 0]
        if nz.size >= 4:
            lo, hi = np.quantile(nz, [0.005, 0.995])
    m = 0.5 * (lo + hi)
    h = (hi - lo) / (2.0 * Z_BAND)
    if not h > 1e-12 * max(1.0, abs(m)):
        m = float(np.median(v))
        h = _fallback_scale(v)
    return np.abs(d - m) / h, dict(lo=float(lo), hi=float(hi), h=float(h))


def judge_j5(X_raw, obs):
    T, C = X_raw.shape
    z = np.full((T, C), np.nan)
    atom = np.zeros((T, C), bool)
    for c in range(C):
        x = np.where(obs[:, c], X_raw[:, c], np.nan)
        if T < 3 or obs[:, c].sum() < 4:
            continue
        d1 = x[1:] - x[:-1]
        d2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
        z1, _ = _band_z(d1)
        z2, _ = _band_z(d2)
        L1 = np.r_[np.nan, z1]  # edge (t-1, t)
        R1 = np.r_[z1, np.nan]  # edge (t, t+1)
        E1 = np.fmin(L1, R1)
        E2 = np.r_[np.nan, z2, np.nan]
        e = np.fmax(E1, E2)
        dl, dr, dd = np.r_[np.nan, d1], np.r_[d1, np.nan], np.r_[np.nan, d2, np.nan]
        zero = lambda a: ~np.isfinite(a) | (a == 0)
        atom[:, c] = zero(dl) & zero(dr) & zero(dd) & np.isfinite(e)
        e[~obs[:, c]] = np.nan
        z[:, c] = e
    lf, info = judge_lfdr(z, "one", NU_JUDGE["J5"], atom=atom)
    return z, lf, info


def judge_j6(X_raw, obs, seed):
    """-> z, lfdr, info, run table [(c, start, end_excl, L)] of the equal-value runs with L >= 2"""
    T, C = X_raw.shape
    z = np.full((T, C), np.nan)
    rt, qs = [], []
    for c in range(C):
        idx = np.flatnonzero(obs[:, c])
        if idx.size < 2:
            qs.append(None)
            continue
        v = X_raw[idx, c]
        st = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
        en = np.r_[st[1:], v.size]
        L = (en - st).astype(np.float64)
        cap = int(np.clip(np.ceil(np.quantile(L, 0.9)), 2, STUCK_MIN))
        A = float(np.sum(np.minimum(L, cap) - 1.0))
        Bn = float(np.sum(L < cap))
        q = (A + 0.5) / (A + Bn + 1.0)
        qs.append(round(q, 6))
        U = np.random.default_rng([seed, c]).random(L.size)
        logp = (L - 1.0) * math.log(q) + np.log(q + U * (1.0 - q))
        multi = L >= 2  # mode guard: share of the channel's runs of about this length
        if multi.any():
            Ls = np.sort(L[multi])
            tol = np.maximum(1.0, np.round(MODE_TOL * L[multi]))
            n_near = np.searchsorted(Ls, L[multi] + tol, "right") - np.searchsorted(
                Ls, L[multi] - tol, "left"
            )
            logp[multi] = np.maximum(logp[multi], np.log(n_near / float(L.size)))
        zr = -ndtri_exp(np.minimum(logp - math.log(2.0), -1e-300))
        z[idx, c] = np.repeat(zr, (en - st))
        for i in np.flatnonzero(L >= 2):
            rt.append((c, int(idx[st[i]]), int(idx[en[i] - 1]) + 1, int(L[i])))
    lf, info = judge_lfdr(z, "one", NU_JUDGE["J6"])
    info["q_geom"] = qs
    return z, lf, info, rt


def kind_of(L, x_seg=None):
    if L <= 3:
        return 0
    if x_seg is not None:
        v = x_seg[np.isfinite(x_seg)]
        if v.size >= STUCK_MIN and np.ptp(v) == 0:
            return 1
    return 2


def lfdr_runs(jid, lf, X_raw):
    """contiguous lfdr < 0.5 cells per channel (NaN breaks a run) -> rows [jid, c, s, e, kind]"""
    out = []
    hit = np.nan_to_num(lf, nan=1.0) < LFDR_THR
    T, C = hit.shape
    for c in range(C):
        d = np.diff(np.r_[0, hit[:, c].astype(np.int8), 0])
        for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            out.append(
                (
                    jid,
                    c,
                    int(s),
                    int(e),
                    kind_of(int(e - s), X_raw[s:e, c] if e - s >= STUCK_MIN else None),
                )
            )
    return out


# ------------------------------------------------------------------------------------------------- J1 and the row judge
def build_ctx(dirty, ts, rel):
    """the Part C context as run_partc_saved builds it (prep without RPCA, v28 channel types, staircase)"""
    from .. import prep
    from ..core_v2 import staircase
    from ..part_a import channels

    ctx, _ = prep.prepare(dirty, ts, rel, {}, with_rpca=False)
    ctx.ctype, ctx.levels = channels.channel_types(ctx, rule="v28")
    return ctx, staircase(ctx)


def judge_j1(ctx, stair, state_dir, stair_mode):
    from ..part_c2 import engine

    st = np.load(os.path.join(state_dir, "state_r2s.npz"))
    gb, gl = np.asarray(st["g_blk"], np.float64), np.asarray(st["g_loc"], np.float64)
    floor = None
    if stair_mode in ("B", "AB") and np.any(stair):
        lev, floor = engine.stair_levels(ctx, stair)
        gb, gl = engine.snap(gb, lev), engine.snap(gl, lev)
    R = engine.residuals(ctx, ctx.X, gb, gl, stair, scale_mode="centred", floor=floor)
    ok = ctx.obs
    return np.where(ok, R["z_loc"], np.nan), np.where(ok, R["z_blk"], np.nan)


def j1_evidence(z_loc, z_blk, how=None):
    how = how or ROW_J1
    a, b = np.abs(z_loc), np.abs(z_blk)
    return dict(loc=a, blk=b, mean=0.5 * (a + b), max=np.fmax(a, b))[how]


def row_mean(z, min_cov=0.0, obs=None):
    """row mean over channels of min(|z|, 10); rows where the judge evaluates < min_cov of the observed channels (J3 is
    evaluated on candidate channels only: a partial row is not a row statistic) or none get the judge's median row mean
    """
    a = np.minimum(np.abs(np.asarray(z, np.float64)), ROW_CLIP)
    ok = np.isfinite(a)
    n = ok.sum(1)
    with np.errstate(invalid="ignore"):
        m = np.where(ok, a, 0.0).sum(1) / n
    m[n == 0] = np.nan
    if min_cov > 0:
        nobs = np.asarray(obs, bool).sum(1) if obs is not None else np.full(len(n), a.shape[1])
        m[n < min_cov * np.maximum(nobs, 1)] = np.nan
    if np.isfinite(m).any():
        m[~np.isfinite(m)] = np.nanmedian(m)
    else:
        m[:] = np.nan
    return m


def row_lfdr_of(row_stat):
    """J4 null: T_3 'upper' on log(row_stat) -> (row_lfdr, info)"""
    x = np.log(np.maximum(row_stat, 1e-6)) if ROW_LOG else row_stat
    lf, info = cell_lfdr(x, "upper", nu=NU_JUDGE["row"])
    info["log"] = bool(ROW_LOG)
    return lf, info


def row_judge_j2(z2, obs=None):

    rs = row_mean(z2, 0.0, obs)
    lf, info = row_lfdr_of(rs)
    info.update(judges=["J2"], n_hit_rows_05=int(np.sum(np.nan_to_num(lf, nan=1.0) < LFDR_THR)))
    return rs, lf, info


def row_judge(evid, obs=None):
    """evid: dict name -> (T, C) evidence (|z| used, clipped at 10) -> row_stat, row_lfdr, row_segs, info"""
    ms = {k: row_mean(v, ROW_MINCOV.get(k, 0.0), obs) for k, v in evid.items()}
    ms = {k: m for k, m in ms.items() if np.isfinite(m).any()}
    row_stat = np.mean(np.stack(list(ms.values())), 0)
    lf, info = row_lfdr_of(row_stat)
    hit = np.nan_to_num(lf, nan=1.0) < LFDR_THR
    d = np.diff(np.r_[0, hit.astype(np.int8), 0])
    segs = [
        (int(s), int(e))
        for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))
        if e - s <= ROW_MAX
    ]
    info.update(
        judges=sorted(ms),
        n_hit_rows=int(hit.sum()),
        n_segs=len(segs),
        rows_in_segs=int(sum(e - s for s, e in segs)),
    )
    return row_stat, lf, np.asarray(segs, np.int32).reshape(-1, 2), info


# ------------------------------------------------------------------------------------------------------------ signals
def _runs_bool(m):
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def oob_stats(oz, obs):
    """out-of-band statistics of |z| (NaN = not evaluated): rate over evaluated cells; row simultaneity = share of OOB
    cells in rows where >= 50 % of the row's OBSERVED channels are OOB, such rows in runs of <= 3; segment-ness = share
    of OOB cells in per-channel OOB runs of >= 4"""
    T, C = oz.shape
    ev = np.isfinite(oz)
    oob = ev & (oz > OOB_Z)
    n_oob = int(oob.sum())
    nob = obs.sum(1)
    rw = (nob > 0) & (oob.sum(1) >= 0.5 * np.maximum(nob, 1))
    keep = np.zeros(T, bool)
    for s, e in zip(*_runs_bool(rw)):
        if e - s <= ROW_MAX:
            keep[s:e] = True
    seg_cells = 0
    for c in range(C):
        for s, e in zip(*_runs_bool(oob[:, c])):
            if e - s >= 4:
                seg_cells += int(e - s)
    return dict(
        coverage=float(ev.sum() / max(obs.sum(), 1)),
        rate=float(n_oob / max(ev.sum(), 1)),
        row_simultaneity=float(oob[keep].sum() / n_oob) if n_oob else 0.0,
        segmentness=float(seg_cells / n_oob) if n_oob else 0.0,
        rate_c=[round(float(oob[:, c].sum() / max(ev[:, c].sum(), 1)), 6) for c in range(C)],
    )


def signals(rel, art, dirty, stair, Z, pis, LF=None, row_segs=None):
    """Z: dict of available z arrays (J1loc, J2, J3, J5, J6); pis: dict judge -> pi0; LF: dict judge -> lfdr array"""
    obs = ~np.isnan(dirty)
    T, C = dirty.shape
    out = dict(rel=rel, T=int(T), C=int(C), version=VERSION, created=time.strftime("%F %T"))
    out["missing_rate"] = float(1.0 - obs.mean())
    out["missing_rate_c"] = [round(float(1.0 - obs[:, c].mean()), 6) for c in range(C)]
    pj = os.path.join(art, "percept", rel, "percept.json")
    if os.path.exists(pj):
        ch = json.load(open(pj)).get("channels", [])
        b = [x.get("b_c") for x in ch]
        t = [x.get("t_c") for x in ch]
        bv = np.array([x for x in b if x is not None], float)
        tv = np.array([x for x in t if x is not None], float)
        out.update(
            b_c=b,
            t_c=t,
            b_mean=float(bv.mean()) if bv.size else None,
            t_mean=float(tv.mean()) if tv.size else None,
            b_median=float(np.median(bv)) if bv.size else None,
            t_median=float(np.median(tv)) if tv.size else None,
        )
    o1 = oob_stats(np.abs(Z["J1loc"]), obs)
    out["oob_J1"] = o1
    if "J3" in Z and np.isfinite(Z["J3"]).any():
        o3 = oob_stats(np.abs(Z["J3"]), obs)
        out["oob_J3"] = o3
        top, src = o3, "J3"
    else:
        top, src = o1, "J1loc_proxy"
    out.update(
        oob_source=src,
        oob_rate=top["rate"],
        oob_rate_c=top["rate_c"],
        row_simultaneity=top["row_simultaneity"],
        segmentness=top["segmentness"],
    )
    for nm, key, two in (("stuck", "J6", False), ("noise", "J5", False), ("cross", "J2", True)):
        if key not in Z:
            continue
        z = Z[key]
        e = np.isfinite(z)
        hit = e & ((np.abs(z) if two else z) > PROBE_Z)
        out[f"share_{nm}_gt4"] = float(hit.sum() / max(e.sum(), 1))
        out[f"share_{nm}_gt4_c"] = [
            round(float(hit[:, c].sum() / max(e[:, c].sum(), 1)), 6) for c in range(C)
        ]
    if LF:
        out["share_lfdr_lt05"] = {}
        for k, lf in LF.items():
            e = np.isfinite(lf)
            out["share_lfdr_lt05"][k] = (
                float(np.sum(e & (lf < LFDR_THR)) / max(e.sum(), 1)) if e.any() else None
            )
    if row_segs is not None:
        out["row_seg_rows_share"] = float(
            sum(int(e) - int(s) for s, e in np.asarray(row_segs).reshape(-1, 2)) / max(T, 1)
        )
        out["row_segs_n"] = int(len(row_segs))
    if stair is not None:
        out["staircase_share"] = float(np.mean(stair)) if C else 0.0
        out["staircase_channels"] = [int(c) for c in np.flatnonzero(stair)]
    out["pi0"] = {k: (float(v) if v is not None and np.isfinite(v) else None) for k, v in pis.items()}
    return out


# ------------------------------------------------------------------------------------------------------------- cache
def judge_dir(art, rel):
    return os.path.join(art, "judges", rel)


def _read_npz(path):
    if not os.path.exists(path):
        return {}
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def update_npz(path, arrays, meta_update=None):
    """read-modify-write of a judges.npz under an fcntl lock (<path>.lock), atomic via temp file + rename; keys not in
    `arrays` are kept; meta (json string) is merged at the top level with meta_update. NFS (local_lock=none, other
    hosts): the file is read through an open fd and committed only if the path still points to the same inode / mtime /
    size as the one read (else re-read and retry, <= 6 attempts). Returns the number of retries."""
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    with open(path + ".lock", "a+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            for attempt in range(6):
                os.listdir(d)  # NFS: revalidate the directory before the path lookup
                cur, sig = {}, None
                if os.path.exists(path):
                    with open(path, "rb") as fh:  # read the inode we opened; remember its identity
                        st = os.fstat(fh.fileno())
                        sig = (st.st_ino, st.st_mtime_ns, st.st_size)
                        with np.load(fh, allow_pickle=False) as f:
                            cur = {k: f[k] for k in f.files}
                meta = json.loads(str(cur["meta"])) if "meta" in cur else {}
                cur.update(arrays)
                if meta_update:
                    meta.update(meta_update)
                cur["meta"] = np.array(json.dumps(meta, default=str))
                tmp = f"{path}.tmp{os.getpid()}"
                with open(tmp, "wb") as fh:
                    np.savez_compressed(fh, **cur)
                os.listdir(d)
                now = None
                if os.path.exists(path):
                    st = os.stat(path)
                    now = (st.st_ino, st.st_mtime_ns, st.st_size)
                if now == sig:  # nobody replaced the file since our read -> commit
                    os.replace(tmp, path)
                    return attempt
                os.remove(tmp)  # changed under us (writer ignoring the lock / stale read): redo
                time.sleep(0.5 * (attempt + 1))
            raise RuntimeError(f"update_npz: {path} kept changing during the update")
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def _atomic_json(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


# -------------------------------------------------------------------------------------------------------------- cells
def _f32(a):
    return np.asarray(a, np.float32)


def run_cell(task, row_only=False):
    rel, art, state = task["rel"], task["art"], task["state"]
    t0 = time.time()
    tm = {}
    path = os.path.join(judge_dir(art, rel), "judges.npz")
    dirty, ts = task["dirty"], task["ts"]
    obs = ~np.isnan(dirty)
    T, C = dirty.shape
    if row_only:
        cur = _read_npz(path)
        need = ("z_J1loc", "z_J1blk", "z_J2")
        if any(k not in cur for k in need):
            raise RuntimeError(f"--row-only: cache incomplete ({[k for k in need if k not in cur]})")
        z1l, z1b = cur["z_J1loc"].astype(np.float64), cur["z_J1blk"].astype(np.float64)
        Z = {"J1loc": z1l, "J2": cur["z_J2"].astype(np.float64)}
        for j in ("J3", "J5", "J6", "J7"):
            if f"z_{j}" in cur:
                Z[j] = cur[f"z_{j}"].astype(np.float64)
        pis = {j: float(cur[f"pi0_{j}"]) for j in ("J2", "J3", "J5", "J6", "J7") if f"pi0_{j}" in cur}
        sp = os.path.join(judge_dir(art, rel), "signals.json")
        stair = None
        if os.path.exists(sp):
            sc = json.load(open(sp)).get("staircase_channels")
            if sc is not None:
                stair = np.zeros(C, bool)
                stair[sc] = True
        if stair is None:
            _, stair = build_ctx(dirty, ts, rel)
        old_meta = json.loads(str(cur["meta"])).get("cpu", {}) if "meta" in cur else {}
        info = dict(old_meta)
    else:

        info = dict(
            version=VERSION,
            rel=rel,
            state=state,
            nu=NU_JUDGE,
            shrink=SHRINK,
            lfdr_thr=LFDR_THR,
            row_j1=ROW_J1,
            lfdr_impl=(
                "J2/J5/J6: part_c2.null.h1_cell_lfdr (atoms NaN -> 1)"
                if USE_H1 and hasattr(_null(), "h1_cell_lfdr")
                else "J2/J5/J6: cpu.cell_lfdr"
            )
            + "; J4 row: cpu.cell_lfdr 'upper'",
        )
        seed = zlib.crc32(rel.encode())
        t = time.time()
        z5, lf5, i5 = judge_j5(dirty, obs)
        tm["J5_s"] = round(time.time() - t, 2)
        t = time.time()
        z6, lf6, i6, rt6 = judge_j6(dirty, obs, seed)
        tm["J6_s"] = round(time.time() - t, 2)
        t = time.time()
        rp, src = task["rpca"], "configured"
        z2, lf2, i2 = judge_j2(dirty, obs, rp)
        tm["J2_s"] = round(time.time() - t, 2)
        t = time.time()
        info.update(rpca_params=rp, rpca_src=src)
        ctx, stair = build_ctx(dirty, ts, rel)
        smode = task["stair"]
        z1l, z1b = judge_j1(ctx, stair, state, smode)
        tm["J1_s"] = round(time.time() - t, 2)
        del ctx
        info.update(stair_mode=smode, n_staircase=int(np.sum(stair)), J2=i2, J5=i5, J6=i6)
        runs = lfdr_runs(2, lf2, dirty) + lfdr_runs(5, lf5, dirty)
        for c, s, e, L in rt6:
            if lf6[s, c] < LFDR_THR:
                runs.append((6, c, s, e, kind_of(L) if L < STUCK_MIN else 1))
        runs = np.asarray(sorted(runs), np.int32).reshape(-1, 5)
        cur = _read_npz(path)
        Z = {"J1loc": z1l, "J2": z2, "J5": z5, "J6": z6}
        if "z_J3" in cur:
            Z["J3"] = cur["z_J3"].astype(np.float64)
        pis = {"J2": i2["pi0"], "J5": i5["pi0"], "J6": i6["pi0"]}
        for j in ("J3", "J7"):
            if f"pi0_{j}" in cur:
                pis[j] = float(cur[f"pi0_{j}"])
        info["runs_count"] = {
            f"J{j}_kind{k}": int(np.sum((runs[:, 0] == j) & (runs[:, 4] == k)))
            for j in (2, 5, 6)
            for k in (0, 1, 2)
        }
    t = time.time()
    evid = {"J1": j1_evidence(z1l, z1b), "J2": Z["J2"]}
    if "J3" in Z:
        evid["J3"] = Z["J3"]
    row_stat, row_lf, row_segs, irow = row_judge(evid, obs)
    rs2, rl2, irow2 = row_judge_j2(Z["J2"], obs)
    tm["J4_s"] = round(time.time() - t, 2)
    pis["row"] = irow["pi0"]
    pis["row_J2"] = irow2["pi0"]
    info["J4"] = irow
    info["J4_J2"] = irow2
    LF = {}
    if row_only:
        for j in ("J2", "J3", "J5", "J6", "J7"):
            if f"lfdr_{j}" in cur:
                LF[j] = cur[f"lfdr_{j}"].astype(np.float64)
    else:
        LF = {"J2": lf2, "J5": lf5, "J6": lf6}
        for j in ("J3", "J7"):
            if f"lfdr_{j}" in cur:
                LF[j] = cur[f"lfdr_{j}"].astype(np.float64)
    sig = signals(rel, art, dirty, stair, Z, pis, LF, row_segs)
    arrays = dict(
        row_stat=_f32(row_stat),
        row_lfdr=_f32(row_lf),
        row_segs=row_segs,
        row_stat_J2=_f32(rs2),
        row_lfdr_J2=_f32(rl2),
    )
    if not row_only:
        arrays.update(
            z_J2=_f32(z2),
            lfdr_J2=_f32(lf2),
            pi0_J2=np.float32(i2["pi0"]),
            side_J2=np.array("two"),
            z_J5=_f32(z5),
            lfdr_J5=_f32(lf5),
            pi0_J5=np.float32(i5["pi0"]),
            side_J5=np.array("one"),
            z_J6=_f32(z6),
            lfdr_J6=_f32(lf6),
            pi0_J6=np.float32(i6["pi0"]),
            side_J6=np.array("one"),
            runs=runs,
            z_J1loc=_f32(z1l),
            z_J1blk=_f32(z1b),
        )
    tm["total_s"] = round(time.time() - t0, 2)
    info.setdefault("timing", {}).update(tm)
    if row_only:
        info["row_recomputed"] = time.strftime("%F %T")
    info["updated"] = time.strftime("%F %T")
    update_npz(path, arrays, {"cpu": info})
    _atomic_json(os.path.join(judge_dir(art, rel), "signals.json"), sig)
    return dict(
        rel=rel,
        split=task["split"],
        status="ok",
        T=int(T),
        C=int(C),
        timing=tm,
        row_only=bool(row_only),
        pi0={k: (round(float(v), 4) if v is not None else None) for k, v in pis.items()},
        n_runs=(int(len(runs)) if not row_only else None),
        n_row_segs=int(len(row_segs)),
        at=time.strftime("%F %T"),
    )
