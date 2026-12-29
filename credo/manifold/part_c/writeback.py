"""CREDO C6: full corrections per type, soft writeback by segment posterior, missing-cell buckets, channel-type
finishing, output assembly (spec 'C6 软写回与输出').

Units: segment parameters come from segment.seg_params (scaled units, except GAIN which is a raw-unit gain); every
corrected value is produced in RAW units directly from X_raw (x_raw - mu q, x_raw / (1 + a), ...), and every observed
cell that is not written is copied from X_raw bit-exactly (no scale round trip).

Full corrections x_type (no shrinkage):
  level >= 4: x - mu          level 1..3 (spike): ghat        ramp: x - (a + b (t - s))      gain: x_raw / (1 + a)
  var >= 64: ghat + F^-1[Pg / (Pg + Pn) F(x - ghat)], Pn = max(0, P_r - Pg), P_r = Welch of the segment residual,
             both PSDs linearly interpolated to the segment's rfft grid       var < 64: ghat + s^2/(s^2 + s_hat^2)(x - ghat)
  stuck: ghat                 shift: x_{t + lag} if t + lag in the segment and observed, else ghat
Soft writeback with one p_j per segment: p < 0.2 unchanged, 0.2..0.8 x - p (x - x_type), > 0.8 x_type.
"""

import numpy as np
from scipy.signal import welch

from ..common import BOUND, COUNT, DISC
from ..seeds import seed_of
from .segment import runs_of

P_LO, P_HI = 0.2, 0.8
SPIKE_MAX = 3
WIENER_MIN = 64
BUCKET_EDGES = (4, 24)  # 1-4, 5-24, > 24
BUCKET_NAMES = ("1-4", "5-24", ">24")


# ------------------------------------------------------------------------------------------------- corrections
def _pg_grid(Pg, sigma):
    Pg = None if Pg is None else np.asarray(Pg, np.float64).ravel()
    if Pg is None or Pg.size < 2 or not np.all(np.isfinite(Pg)):
        return np.array([0.0, 0.5]), np.full(
            2, 2.0 * float(sigma) ** 2
        )  # white: one-sided density 2 sigma^2
    return np.linspace(0.0, 0.5, Pg.size), Pg


def wiener(x, g, Pg, sigma=1.0, nperseg=256):
    """frequency-domain Wiener fusion of one segment (scaled units). x, g: (L,); Pg: Welch PSD (one-sided density,
    frequencies linspace(0, 0.5, len(Pg))) of the clean prediction residual. Missing x -> residual 0."""
    x = np.asarray(x, np.float64)
    g = np.asarray(g, np.float64)
    L = x.size
    res = np.where(np.isfinite(x), x - g, 0.0)
    f = np.fft.rfftfreq(L)
    fg, pg = _pg_grid(Pg, sigma)
    Pgf = np.interp(f, fg, pg)
    fr, pr = welch(res, nperseg=min(int(nperseg), L))
    Prf = np.interp(f, fr, pr)
    Pn = np.maximum(0.0, Prf - Pgf)
    den = Pgf + Pn
    gain = np.divide(Pgf, den, out=np.ones_like(den), where=den > 0)
    return g + np.fft.irfft(gain * np.fft.rfft(res), n=L)


def full_correction(seg, x_raw, x, ghat, med, q, sigma, Pg=None):
    """x_type for the cells [seg.s, seg.e) of channel seg.c in RAW units (NaN at missing cells). x_raw, x, ghat: (T,)
    arrays of that channel (raw, scaled, scaled); med, q, sigma: scalars of the channel; Pg: that channel's PSD.
    """
    s, e = seg.s, seg.e
    L = e - s
    xr = np.asarray(x_raw[s:e], np.float64)
    gr = ghat[s:e] * q + med
    P = seg.params
    t = seg.type
    if t == "level":
        out = xr - P.get("mu", 0.0) * q if L > SPIKE_MAX else gr.copy()
    elif t == "ramp":
        out = xr - (P.get("a", 0.0) + P.get("b", 0.0) * np.arange(L)) * q
    elif t == "gain":
        den = 1.0 + P.get("a", 0.0)
        out = (
            xr / den if 0.25 <= den <= 4.0 else gr.copy()
        )  # outside, the observation carries no usable signal -> prediction
    elif t == "var":
        if L >= WIENER_MIN:
            out = wiener(x[s:e], ghat[s:e], Pg, sigma) * q + med
        else:
            s2 = float(sigma) ** 2
            tot = s2 + P.get("s2", 0.0)
            wt = s2 / tot if tot > 0 else 1.0
            out = gr + wt * (xr - gr)
    elif t == "stuck":
        out = gr.copy()
    elif t == "shift":
        lag = int(P.get("lag", 0))
        idx = np.arange(s, e) + lag
        ic = np.clip(idx, 0, len(x_raw) - 1)
        src = np.asarray(x_raw, np.float64)[ic]
        valid = (idx >= s) & (idx < e) & np.isfinite(src)
        out = np.where(valid, src, gr)
    else:
        out = xr.copy()
    out = np.asarray(out, np.float64)
    out[~np.isfinite(xr)] = np.nan
    return out


def soft_writeback(Y, written, X_raw, X, ghat, segs, p, med, q, sigma, Pg, obs=None, lo=P_LO, hi=P_HI):
    """in place on Y (T,C raw, initialised as a copy of X_raw) and written (T,C bool). Segments are applied in
    decreasing p; a cell already written by a higher-p segment is not rewritten. sigma: (C,); Pg: per-channel PSDs.
    Returns {type: [n_segments_applied, n_cells_written]}."""
    p = np.asarray(p, np.float64)
    obs = np.isfinite(X_raw) if obs is None else obs
    counts = {}
    for i in sorted(range(len(segs)), key=lambda j: (-p[j], j)):
        pj = float(p[i])
        if not pj >= lo:
            break
        sg = segs[i]
        c = sg.c
        xh = full_correction(
            sg, X_raw[:, c], X[:, c], ghat[:, c], med[c], q[c], sigma[c], None if Pg is None else Pg[c]
        )
        sl = slice(sg.s, sg.e)
        xr = X_raw[sl, c]
        m = obs[sl, c] & ~written[sl, c] & np.isfinite(xh)
        if not m.any():
            continue
        val = xh if pj > hi else xr - pj * (xr - xh)
        val = np.where(
            np.abs(val - xr) <= 1e-12 * np.maximum(1.0, np.abs(xr)), xr, val
        )  # round-off only: keep x
        col = Y[sl, c]
        col[m] = val[m]
        Y[sl, c] = col
        written[sl, c] |= m
        cnt = counts.setdefault(sg.type, [0, 0])
        cnt[0] += 1
        cnt[1] += int(m.sum())
    return counts


# ------------------------------------------------------------------------------------------------ missing buckets
def _bucket(lengths):
    return np.digitize(np.asarray(lengths), [BUCKET_EDGES[0] + 0.5, BUCKET_EDGES[1] + 0.5])


def missing_runs(obs):
    """list of (c, s, e) of the missing runs"""
    out = []
    for c in range(obs.shape[1]):
        s, e = runs_of(~obs[:, c])
        out += [(c, int(a), int(b)) for a, b in zip(s, e)]
    return out


def missing_buckets(X, ghat, obs, val_anchor, rng, max_holes=2000, max_cells=2_000_000):
    """carve holes into validation-anchor runs with the length distribution of the real missing runs (per bucket
    1-4 / 5-24 / > 24), compare the prediction ghat with linear interpolation between the hole's two neighbours (scaled
    SSE). Returns dict(choice=[3 x 'ghat' | 'r0'], sse_pred, sse_lin, n_holes, n_real). No evidence -> 'r0'.
    """
    mr = missing_runs(obs)
    real = np.array([e - s for _, s, e in mr], np.int64)
    rb = _bucket(real) if real.size else np.zeros(0, int)
    val = np.asarray(val_anchor, bool) & obs & np.isfinite(X)
    rc, ra, rbnd = [], [], []
    for c in range(X.shape[1]):
        s, e = runs_of(val[:, c])
        rc.append(np.full(s.size, c))
        ra.append(s)
        rbnd.append(e)
    rc, ra, rbnd = (np.concatenate(z) if z else np.zeros(0, np.int64) for z in (rc, ra, rbnd))
    rlen = rbnd - ra
    out = dict(
        choice=["r0"] * 3,
        sse_pred=[np.nan] * 3,
        sse_lin=[np.nan] * 3,
        n_holes=[0] * 3,
        n_real=[int((rb == k).sum()) for k in range(3)],
    )
    if rlen.size == 0 or rlen.max() < 3:
        return out
    cum = np.cumsum(rlen)
    N = int(cum[-1])
    maxfit = int(rlen.max()) - 2
    for k in range(3):
        lens = real[rb == k]
        if lens.size == 0:
            continue
        nh = int(min(max_holes, max(50, max_cells // max(1, int(lens.mean())))))
        Ls = np.minimum(rng.choice(lens, nh), maxfit)
        hs = np.full(nh, -1, np.int64)
        hc = np.zeros(nh, np.int64)
        pend = np.arange(nh)
        for _ in range(60):
            if pend.size == 0:
                break
            pos = rng.integers(0, N, pend.size)
            j = np.searchsorted(cum, pos, side="right")
            start = ra[j] + (pos - (cum[j] - rlen[j]))
            fit = (start >= ra[j] + 1) & (start + Ls[pend] <= rbnd[j] - 1)
            hs[pend[fit]] = start[fit]
            hc[pend[fit]] = rc[j[fit]]
            pend = pend[~fit]
        g = hs >= 0
        if not g.any():
            continue
        Lg, hsg, hcg = Ls[g], hs[g], hc[g]
        hid = np.repeat(np.arange(Lg.size), Lg)
        off = np.arange(hid.size) - np.repeat(np.cumsum(Lg) - Lg, Lg)
        tt = hsg[hid] + off
        cc = hcg[hid]
        xt = X[tt, cc]
        left = X[hsg - 1, hcg][hid]
        right = X[hsg + Lg, hcg][hid]
        lin = left + (right - left) * (off + 1) / (Lg[hid] + 1)
        if callable(ghat):
            hm = np.zeros(X.shape, bool)
            hm[tt, cc] = True
            gk = ghat(hm)
        else:
            gk = ghat
        sp = float(np.sum((gk[tt, cc] - xt) ** 2))
        sl = float(np.sum((lin - xt) ** 2))
        out["sse_pred"][k], out["sse_lin"][k], out["n_holes"][k] = sp, sl, int(Lg.size)
        out["choice"][k] = "ghat" if sp < sl else "r0"
    return out


def fill_missing(Y, ghat, med, q, obs, R0, choice):
    """fill the missing cells of Y (raw) per bucket of their missing-run length: ghat (raw) or R0. Returns mask."""
    filled = np.zeros(Y.shape, bool)
    for c, s, e in missing_runs(obs):
        k = int(_bucket([e - s])[0])
        if choice[k] == "ghat":
            Y[s:e, c] = ghat[s:e, c] * q[c] + med[c]
        else:
            Y[s:e, c] = R0[s:e, c]
        filled[s:e, c] = True
    return filled


# ------------------------------------------------------------------------------------------------ type finishing
DISC_GUARD = False


def finish_types(Y, touched, ctype, levels, X_raw, obs, med, q):
    """in place, only on touched cells: DISC -> nearest level (snapped to observed raw values), BOUND -> clip to the
    observed range, COUNT -> monotone (>= running max before, <= next untouched value after)."""
    for c in range(Y.shape[1]):
        m = touched[:, c]
        if not m.any():
            continue
        ov = X_raw[obs[:, c], c]
        if ov.size == 0:
            continue
        ct = int(ctype[c])
        if ct == DISC:
            uniq = np.unique(ov)
            lv = levels[c] if levels is not None else None
            if lv is not None and len(lv):
                lr = np.asarray(lv, np.float64) * q[c] + med[c]
                lr = np.unique(uniq[np.abs(uniq[None, :] - lr[:, None]).argmin(1)])
            elif uniq.size <= 256:
                lr = uniq
            else:
                continue
            y = Y[m, c]
            pos = np.clip(np.searchsorted(lr, y), 1, max(1, lr.size - 1))
            if lr.size == 1:
                ys = np.full(y.shape, lr[0])
            else:
                left, right = lr[pos - 1], lr[pos]
                ys = np.where(np.abs(y - left) <= np.abs(right - y), left, right)
            if DISC_GUARD:
                span = float(lr[-1] - lr[0]) if lr.size > 1 else 0.0
                span = span if span > 0 else float(np.nanstd(ov))
                ys = np.where((y < lr[0] - span) | (y > lr[-1] + span), y, ys)
            Y[m, c] = ys
        elif ct == BOUND:
            Y[m, c] = np.clip(Y[m, c], ov.min(), ov.max())
        elif ct == COUNT:
            y = Y[:, c]
            fin = np.where(np.isfinite(y), y, -np.inf)
            prev = np.concatenate([[-np.inf], np.maximum.accumulate(fin)[:-1]])
            y2 = y.copy()
            y2[m] = np.maximum(y[m], prev[m])
            unt = np.where(~m & np.isfinite(y), y, np.inf)
            nxt = np.concatenate([np.minimum.accumulate(unt[::-1])[::-1][1:], [np.inf]])
            y2[m] = np.minimum(y2[m], nxt[m])
            Y[m, c] = y2[m]
    return Y


# ------------------------------------------------------------------------------------------------------- assembly
def _r0(X_raw):
    Y = np.array(X_raw, np.float64, copy=True)
    t = np.arange(len(Y))
    for c in range(Y.shape[1]):
        m = np.isnan(Y[:, c])
        if m.any() and (~m).any():
            Y[m, c] = np.interp(t[m], t[~m], Y[~m, c])
        elif m.all():
            Y[:, c] = 0.0
    return Y


def finish(ctx, segs, p, ghat, st, R0=None, lo=P_LO, hi=P_HI, bucket_rng=None):
    """C6 output. segs: list of Seg; p: (n,) posteriors; ghat: (T,C) scaled; st: {fold_id: (sig, phi, sigw, Pg)} (the
    stats of the fold that contains the segment are used); R0: (T,C) raw R0-filled array.
    Returns (Y_raw (T,C) float64 without NaN, flags (T,C) bool, info dict)."""
    X_raw = ctx.X_raw
    obs = ctx.obs
    R0 = _r0(X_raw) if R0 is None else np.asarray(R0, np.float64)
    Y = X_raw.copy()
    written = np.zeros(Y.shape, bool)
    p = np.asarray(p, np.float64)
    by_fold = {}
    keys = list(st.keys())
    for i, sg in enumerate(segs):
        f = sg.params.get("fold", int(ctx.fold[sg.s]) if ctx.fold is not None else keys[0])
        by_fold.setdefault(f if f in st else keys[0], []).append(i)
    order = sorted(range(len(segs)), key=lambda j: (-p[j], j))
    rank = np.empty(len(segs), np.int64)
    rank[order] = np.arange(len(segs))
    # apply folds in an interleaved p order so the 'higher p wins on overlap' rule holds across folds
    counts = {}
    for f, idx in sorted(by_fold.items(), key=lambda kv: rank[kv[1]].min()):
        sig, _phi, _sigw, Pg = st[f]
        cts = soft_writeback(
            Y,
            written,
            X_raw,
            ctx.X,
            ghat,
            [segs[i] for i in idx],
            p[idx],
            ctx.med,
            ctx.q,
            np.asarray(sig, np.float64),
            Pg,
            obs,
            lo,
            hi,
        )
        for k, v in cts.items():
            a = counts.setdefault(k, [0, 0])
            a[0] += v[0]
            a[1] += v[1]
    rng = (
        bucket_rng
        if bucket_rng is not None
        else np.random.default_rng(seed_of(ctx.run_id, "missing_buckets", 0))
    )
    mb = missing_buckets(ctx.X, ghat, obs, ctx.val_anchor, rng)
    filled = fill_missing(Y, ghat, ctx.med, ctx.q, obs, R0, mb["choice"])
    finish_types(Y, written | filled, ctx.ctype, ctx.levels, X_raw, obs, ctx.med, ctx.q)
    bad = ~np.isfinite(Y)
    if bad.any():
        Y[bad] = R0[bad]
        Y[~np.isfinite(Y)] = 0.0
    assert Y.shape == X_raw.shape and np.isfinite(Y).all()
    same = Y.view(np.int64) == np.where(obs, X_raw, 0.0).view(np.int64)
    flags = (obs & ~same) | ~obs
    info = dict(
        by_type={k: int(v[0]) for k, v in counts.items()},
        by_type_cells={k: int(v[1]) for k, v in counts.items()},
        n_modified=int((obs & ~same).sum()),
        n_filled=int((~obs).sum()),
        missing_buckets=dict(names=list(BUCKET_NAMES), **mb),
    )
    return Y, flags, info
