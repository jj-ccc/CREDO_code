import math

import numpy as np

from ..common import CONT, DISC
from .segment import Seg2, _returns, _returns_rl, _robust_levels, _NORL, _split_at

SPIKE_Z = 4.0
NOISE_WIN = 32
NOISE_RMS = 1.5
NOISE_MIN = 16
FLANK_W = 256
MAXLEN = 4096


def _runs(mask):
    d = np.diff(np.r_[0, np.asarray(mask, np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _cuts(ctx):
    if getattr(ctx, "fold", None) is None:
        return None
    return (np.flatnonzero(np.diff(np.asarray(ctx.fold)) != 0) + 1).astype(np.int64)


def spike_bypass(ctx, x, z_loc, stair, stair_mode="A", include_stair=False, trust=None):

    out = []
    obs = np.asarray(ctx.obs, bool) & np.isfinite(x)
    cuts = _cuts(ctx)
    for c in range(ctx.C):
        ct = int(ctx.ctype[c]) if ctx.ctype is not None else CONT
        md = stair_mode[c] if isinstance(stair_mode, (list, tuple)) else stair_mode
        if ct == DISC or (
            stair is not None and stair[c] and md in ("A", "B", "AB") and not include_stair
        ):
            continue
        xo = np.ascontiguousarray(obs[:, c])
        xx = np.ascontiguousarray(np.where(xo, x[:, c], 0.0))
        zl = z_loc[:, c]
        hot = xo & np.isfinite(zl) & (np.abs(np.nan_to_num(zl)) > SPIKE_Z)
        s_, e_ = _split_at(*_runs(hot), cuts)
        rl = _NORL
        if trust is not None and len(s_):
            rl = _robust_levels(xx, np.ascontiguousarray(xo & np.asarray(trust[:, c], bool)))
        for s0, e0 in zip(s_.tolist(), e_.tolist()):
            L = e0 - s0
            if L > 3 or not _returns_rl(s0, e0, xx, xo, rl):
                continue
            Z = float(np.mean(zl[s0:e0]) * math.sqrt(L))
            p = {
                "L": L,
                "n_obs": L,
                "rho": 0.0,
                "L_eff": float(L),
                "bypass": True,
                "stair": bool(stair[c]) if stair is not None else False,
                "ctype": ct,
                "mu_z": float(np.mean(zl[s0:e0])),
            }
            if ctx.fold is not None:
                p["fold"] = int(ctx.fold[s0])
            out.append(Seg2(int(c), int(s0), int(e0), "spike", p, Z))
    return out


def _flank_mean_sq(z2, ok, s, e, W=FLANK_W):
    T = z2.shape[0]
    a0, a1 = max(0, s - W - 8), max(0, s - 8)
    b0, b1 = min(T, e + 8), min(T, e + W + 8)
    m = np.r_[ok[a0:a1], ok[b0:b1]]
    v = np.r_[z2[a0:a1], z2[b0:b1]]
    return float(v[m].mean()) if m.any() else float("nan")


def var_ratio(z_loc, obs, c, s, e):
    zl = z_loc[:, c]
    ok = obs[:, c] & np.isfinite(zl)
    z2 = np.where(ok, zl, 0.0) ** 2
    seg = ok[s:e]
    if not seg.any():
        return float("nan"), 0
    inside = float(z2[s:e][seg].mean())
    fl = _flank_mean_sq(z2, ok, s, e)
    return (inside / fl if fl and np.isfinite(fl) and fl > 0 else float("nan")), int(seg.sum())


def noise_bypass(ctx, x, z_loc, stair):
    out = []
    obs = np.asarray(ctx.obs, bool) & np.isfinite(x)
    cuts = _cuts(ctx)
    k = np.ones(NOISE_WIN)
    for c in range(ctx.C):
        ct = int(ctx.ctype[c]) if ctx.ctype is not None else CONT
        if ct == DISC or (stair is not None and stair[c]):
            continue
        zl = z_loc[:, c]
        ok = obs[:, c] & np.isfinite(zl)
        z2 = np.where(ok, zl, 0.0) ** 2
        num = np.convolve(z2, k, mode="same")
        den = np.convolve(ok.astype(np.float64), k, mode="same")
        rms = np.sqrt(np.where(den > 0, num / np.maximum(den, 1), 0.0))
        hot = ok & (rms > NOISE_RMS)
        s_, e_ = _split_at(*_runs(hot), cuts)
        for s0, e0 in zip(s_.tolist(), e_.tolist()):
            if e0 - s0 < NOISE_MIN:
                continue
            nck = -(-(e0 - s0) // MAXLEN)
            bounds = [s0 + ((e0 - s0) * i) // nck for i in range(nck + 1)]
            for a, b in zip(bounds[:-1], bounds[1:]):
                v, n = var_ratio(z_loc, obs, c, a, b)
                if n < NOISE_MIN or not np.isfinite(v) or v <= 0:
                    continue
                Z = float(math.log(v) / math.sqrt(2.0 / n))
                p = {
                    "L": b - a,
                    "n_obs": n,
                    "rho": 0.0,
                    "L_eff": float(n),
                    "v": float(v),
                    "bypass": True,
                    "stair": False,
                    "ctype": ct,
                }
                if ctx.fold is not None:
                    p["fold"] = int(ctx.fold[a])
                out.append(Seg2(int(c), int(a), int(b), "noise", p, Z))
    return out


def resolve_overlaps(segs, lfdr, p, z_loc, obs, mode="lfdr"):
    """in place on lfdr / p: overlapping (bypass, PELT) pairs on one channel keep the segment with the smaller lfdr; a bypass
    noise segment against a PELT struct segment keeps the larger local-residual variance ratio. Returns the number dropped.
    """
    byc = {}
    for i, sg in enumerate(segs):
        byc.setdefault(sg.c, []).append(i)
    dropped = 0
    for c, idx in byc.items():
        idx = sorted(idx, key=lambda i: segs[i].s)
        bp = [i for i in idx if isinstance(segs[i].params, dict) and segs[i].params.get("bypass")]
        pe = [i for i in idx if not (isinstance(segs[i].params, dict) and segs[i].params.get("bypass"))]
        if not bp or not pe:
            continue
        ps = np.array([segs[i].s for i in pe])
        pe_e = np.array([segs[i].e for i in pe])
        for i in bp:
            a, b = segs[i].s, segs[i].e
            hit = [pe[j] for j in np.flatnonzero((ps < b) & (pe_e > a))]
            for j in hit:
                if lfdr[i] >= 1.0 and lfdr[j] >= 1.0:
                    continue
                if mode == "short" and (segs[j].e - segs[j].s) > (b - a):
                    continue  # P1' / P2': a longer PELT segment is kept with the bypass one
                if segs[i].type == "noise" and segs[j].type == "struct":
                    vi, _ = var_ratio(z_loc, obs, c, a, b)
                    vj, _ = var_ratio(z_loc, obs, c, segs[j].s, segs[j].e)
                    lose = j if (np.nan_to_num(vi, nan=-1) >= np.nan_to_num(vj, nan=-1)) else i
                else:
                    lose = j if lfdr[i] < lfdr[j] else i
                if lfdr[lose] < 1.0:
                    dropped += 1
                lfdr[lose], p[lose] = 1.0, 0.0
    return dropped
