import numpy as np
from scipy.signal import welch
from scipy.stats import trim_mean

from ..part_c.writeback import BUCKET_NAMES, _r0, fill_missing, finish_types, missing_buckets
from ..seeds import seed_of

P_LO, P_HI = 0.2, 0.8
WIENER_MIN = 64
FLANK = 512
FLANK_SEARCH = 8 * FLANK
MIN_FLANK = 64
MIN_FLANK_ANY = 16
NPERSEG_MAX = 64
NPERSEG_MIN = 32
GAIN_RANGE = (0.25, 4.0)
TRIM = 0.1


# ------------------------------------------------------------------------------------------------------- helpers
def _runs(idx):
    """contiguous runs of a sorted int index array -> list of arrays"""
    if idx.size == 0:
        return []
    br = np.flatnonzero(np.diff(idx) != 1) + 1
    return np.split(idx, br)


def flank_cells(s, e, ok_c, cand_c=None, n_side=FLANK, search=FLANK_SEARCH, min_cells=MIN_FLANK):
    """sorted indices of the flank cells of segment [s, e) of one channel (see module docstring). ok_c: (T,) usable
    (observed, finite) cells of the channel; cand_c: (T,) candidate mask or None. Returns (idx, rule)."""
    T = ok_c.shape[0]
    good = ok_c & ~cand_c if cand_c is not None else ok_c
    left = np.arange(max(0, s - n_side), s)
    right = np.arange(e, min(T, e + n_side))
    idx = np.concatenate([left[good[left]], right[good[right]]])
    if idx.size >= min_cells:
        return idx, "flank512"
    l2 = np.arange(max(0, s - search), s)
    r2 = np.arange(e, min(T, e + search))
    idx = np.concatenate([l2[good[l2]][-n_side:], r2[good[r2]][:n_side]])
    if idx.size >= min_cells:
        return idx, "extended"
    idx = np.concatenate([left[ok_c[left]], right[ok_c[right]]])
    return idx, "with_candidates"


def _nperseg(L):
    return int(np.clip(L // 8, NPERSEG_MIN, NPERSEG_MAX))


def flank_psd(r, idx, nperseg):
    """Welch PSD averaged over the contiguous runs of idx (length >= nperseg). Returns (f, P) or None."""
    acc, wsum, fr = None, 0.0, None
    step = nperseg - nperseg // 2
    for run in _runs(idx):
        if run.size < nperseg:
            continue
        f, P = welch(r[run], nperseg=nperseg, noverlap=nperseg // 2, detrend=False)
        k = 1 + (run.size - nperseg) // step
        acc = P * k if acc is None else acc + P * k
        wsum += k
        fr = f
    if acc is None:
        return None
    return fr, acc / wsum


NOISE_BAND = False
AS_MISSING = None
MISSING_DIRECT = False
NOISE_WB = None


def band_reference(gb, gl, rb_full, rl_full, fidx, nps, L):

    Pb, Pl = flank_psd(rb_full, fidx, nps), flank_psd(rl_full, fidx, nps)
    if Pb is None or Pl is None:
        return None
    f = np.fft.rfftfreq(L)
    Pbf, Plf = np.interp(f, Pb[0], Pb[1]), np.interp(f, Pl[0], Pl[1])
    hit = np.flatnonzero((Plf < Pbf) & (f > 0))
    if hit.size == 0:
        return None
    hi = f >= f[hit[0]]
    gl = np.where(np.isfinite(gl), gl, gb)
    Gref = np.where(hi, np.fft.rfft(gl), np.fft.rfft(gb))
    return np.fft.irfft(Gref, n=L), (f, np.where(hi, Plf, Pbf))


def wiener_fuse(res_seg, ok_seg, r_flank_vals=None, Pe=None, nperseg=None):
    """local Wiener fusion of one segment (scaled units). res_seg: (L,) x - g (any value at unobserved cells, set to 0);
    Pe: (f, P) flank PSD or None -> white from r_flank_vals. Returns (filtered residual (L,), gain on the rfft grid).
    """
    L = res_seg.size
    nperseg = _nperseg(L) if nperseg is None else int(nperseg)
    res = np.where(ok_seg, res_seg, 0.0)
    f = np.fft.rfftfreq(L)
    if Pe is None:
        se2 = (
            float(np.mean(np.asarray(r_flank_vals) ** 2))
            if r_flank_vals is not None and len(r_flank_vals)
            else 0.0
        )
        Pef = np.full(f.size, 2.0 * se2)
    else:
        Pef = np.interp(f, Pe[0], Pe[1])
    fr, Pr = welch(res, nperseg=min(nperseg, L), noverlap=min(nperseg, L) // 2, detrend=False)
    Prf = np.interp(f, fr, Pr)
    Pn = np.maximum(0.0, Prf - Pef)
    den = Pef + Pn
    gain = np.divide(Pef, den, out=np.ones_like(den), where=den > 0)
    return np.fft.irfft(gain * np.fft.rfft(res), n=L), gain


def _lag_of(params):
    for k in ("lag", "ell", "l", "shift"):
        if k in params:
            return int(params[k])
    return 0


def full_correction2(seg, ctx, g_blk, g_loc, r_blk, cand, g_fill=None):

    c, s, e = int(seg.c), int(seg.s), int(seg.e)
    L = e - s
    T = ctx.X_raw.shape[0]
    med, q = float(ctx.med[c]), float(ctx.q[c])
    xcol = np.asarray(ctx.X_raw[:, c], np.float64)
    ok_col = np.asarray(ctx.obs[:, c], bool) & np.isfinite(xcol)
    xr = xcol[s:e]
    ok = ok_col[s:e]
    if g_fill is not None:
        g_loc = g_fill
        gb = np.asarray(g_fill[s:e, c], np.float64)
        rb = np.where(ok, np.asarray(ctx.X[s:e, c], np.float64) - gb, 0.0)
    else:
        gb = np.asarray(g_blk[s:e, c], np.float64)
        rb = np.asarray(r_blk[s:e, c], np.float64)
    gr = gb * q + med
    okr = ok & np.isfinite(rb)
    P = seg.params if isinstance(seg.params, dict) else {}
    t = seg.type
    if t == "offlevel":
        lv = np.asarray(P.get("levels") or [], np.float64)
        if lv.size:
            out = lv[np.abs(gb[:, None] - lv[None, :]).argmin(1)] * q + med
        else:
            out = gr.copy()
    elif P.get("snapB"):
        out = gr.copy()
    elif t == "level" and P.get("plateau_raw") is not None:
        out = np.full(L, float(P["plateau_raw"]))
    elif t == "level":
        mu = float(trim_mean(rb[okr], TRIM)) if okr.any() else 0.0
        out = xr - mu * q
    elif t == "spike":
        out = np.asarray(g_loc[s:e, c], np.float64) * q + med
    elif t == "ramp":
        tt = np.arange(L, dtype=np.float64)
        if okr.sum() >= 2:
            A = np.stack([np.ones(int(okr.sum())), tt[okr]], 1)
            (a, b), *_ = np.linalg.lstsq(A, rb[okr], rcond=None)
        else:
            a, b = (float(rb[okr].mean()) if okr.any() else 0.0), 0.0
        out = xr - (a + b * tt) * q
    elif t == "gain":
        m = ok & np.isfinite(gr)
        den = float(np.sum(gr[m] ** 2))
        k = float(np.sum(xr[m] * gr[m]) / den) if den > 0 else np.nan
        out = xr / k if (np.isfinite(k) and GAIN_RANGE[0] <= k <= GAIN_RANGE[1]) else gr.copy()
    elif t == "noise" and NOISE_WB is not None:
        out = NOISE_WB.correct(seg, ctx, r_blk, cand)
    elif t in ("noise", "struct"):
        rfull = np.asarray(r_blk[:, c], np.float64)
        fidx, _rule = flank_cells(
            s, e, ok_col & np.isfinite(rfull), None if cand is None else np.asarray(cand[:, c], bool)
        )
        res = np.where(ok, np.asarray(ctx.X[s:e, c], np.float64) - gb, 0.0)
        res = np.where(np.isfinite(res), res, 0.0)
        if fidx.size < MIN_FLANK_ANY or not okr.any():
            out = xr.copy()
        elif L < WIENER_MIN:
            se2 = float(np.mean(rfull[fidx] ** 2))
            sr2 = float(np.mean(rb[okr] ** 2))
            sn2 = max(0.0, sr2 - se2)
            w = se2 / (se2 + sn2) if se2 + sn2 > 0 else 1.0
            out = gr + w * (xr - gr)
        else:
            nps = _nperseg(L)
            br = None
            if NOISE_BAND and t == "noise":
                rl_full = np.where(
                    ok_col,
                    np.asarray(ctx.X[:, c], np.float64) - np.asarray(g_loc[:, c], np.float64),
                    0.0,
                )
                rl_full = np.where(np.isfinite(rl_full), rl_full, 0.0)
                br = band_reference(
                    gb, np.asarray(g_loc[s:e, c], np.float64), rfull, rl_full, fidx, nps, L
                )
            if br is not None:
                gref, Pe = br
                res2 = np.where(ok, np.asarray(ctx.X[s:e, c], np.float64) - gref, 0.0)
                filt, _g = wiener_fuse(np.where(np.isfinite(res2), res2, 0.0), ok, None, Pe, nps)
                out = (gref + filt) * q + med
            else:
                Pe = flank_psd(rfull, fidx, nps)
                filt, _g = wiener_fuse(res, ok, rfull[fidx], Pe, nps)
                out = (gb + filt) * q + med
    elif t == "stuck":
        out = gr.copy()
    elif t == "shift":
        lag = _lag_of(P)
        idx = np.arange(s, e) + lag
        ic = np.clip(idx, 0, T - 1)
        src = xcol[ic]
        valid = (idx >= s) & (idx < e) & ok_col[ic]
        out = np.where(valid, src, gr)
    else:
        out = xr.copy()
    out = np.asarray(out, np.float64)
    out[~ok] = np.nan
    return out


def soft_writeback2(
    Y,
    written,
    ctx,
    segs,
    p,
    accepted,
    g_blk,
    g_loc,
    r_blk,
    cand,
    lo=P_LO,
    hi=P_HI,
    hard=False,
    g_fill=None,
    fill_types=None,
):
    """in place on Y (raw, initialised from X_raw) and written (bool). Accepted segments with p >= lo, decreasing p.
    Returns {type: [n_segments_applied, n_cells_written]}."""
    X_raw = ctx.X_raw
    obs = np.asarray(ctx.obs, bool) & np.isfinite(X_raw)
    p = np.asarray(p, np.float64)
    acc = np.asarray(accepted, bool)
    counts = {}
    for i in sorted(np.flatnonzero(acc & (p >= lo)).tolist(), key=lambda j: (-p[j], j)):
        sg = segs[i]
        pj = float(p[i])
        c, s, e = int(sg.c), int(sg.s), int(sg.e)
        gf = g_fill if (fill_types is None or sg.type in fill_types) else None
        xh = full_correction2(sg, ctx, g_blk, g_loc, r_blk, cand, g_fill=gf)
        xr = X_raw[s:e, c]
        m = obs[s:e, c] & ~written[s:e, c] & np.isfinite(xh)
        if not m.any():
            continue
        if hard:
            if pj < 0.5:
                continue
            val = xh
        else:
            val = xh if pj > hi else xr - pj * (xr - xh)
        val = np.where(
            np.abs(val - xr) <= 1e-12 * np.maximum(1.0, np.abs(xr)), xr, val
        )  # round-off only: keep x
        col = Y[s:e, c]
        col[m] = val[m]
        Y[s:e, c] = col
        written[s:e, c] |= m
        cnt = counts.setdefault(sg.type, [0, 0])
        cnt[0] += 1
        cnt[1] += int(m.sum())
    return counts


def finish2(
    ctx,
    segs,
    p,
    accepted,
    g_blk,
    g_loc,
    cand,
    R0=None,
    val_anchor=None,
    lo=P_LO,
    hi=P_HI,
    bucket_rng=None,
    hard=False,
    g_fill=None,
    g_fill_val=None,
    fill_types=None,
):

    X_raw = np.asarray(ctx.X_raw, np.float64)
    obs = np.asarray(ctx.obs, bool) & np.isfinite(X_raw)
    R0 = _r0(X_raw) if R0 is None else np.asarray(R0, np.float64)
    va = val_anchor if val_anchor is not None else getattr(ctx, "val_anchor", None)
    va = np.zeros(X_raw.shape, bool) if va is None else np.asarray(va, bool)
    g_blk = np.asarray(g_blk, np.float64)
    r_blk = np.where(obs, ctx.X - g_blk, 0.0)
    Y = X_raw.copy()
    written = np.zeros(Y.shape, bool)
    counts = soft_writeback2(
        Y,
        written,
        ctx,
        segs,
        p,
        accepted,
        g_blk,
        g_loc,
        r_blk,
        cand,
        lo,
        hi,
        hard=hard,
        g_fill=g_fill,
        fill_types=fill_types,
    )
    rng = (
        bucket_rng
        if bucket_rng is not None
        else np.random.default_rng(seed_of(ctx.run_id, "missing_buckets", 0))
    )
    g_miss = g_blk if g_fill is None else np.asarray(g_fill, np.float64)
    obs_m = obs if AS_MISSING is None else obs & ~np.asarray(AS_MISSING, bool)
    if MISSING_DIRECT and g_fill is not None:
        mb = dict(
            choice=["ghat"] * 3,
            sse_pred=[np.nan] * 3,
            sse_lin=[np.nan] * 3,
            n_holes=[0] * 3,
            n_real=[0] * 3,
            direct=True,
        )
    else:
        mb = missing_buckets(
            ctx.X,
            (g_fill_val if (g_fill is not None and g_fill_val is not None) else g_miss),
            obs_m,
            va,
            rng,
        )
    filled = fill_missing(Y, g_miss, ctx.med, ctx.q, obs_m, R0, mb["choice"])
    finish_types(
        Y,
        written | filled,
        ctx.ctype if ctx.ctype is not None else np.zeros(Y.shape[1], np.int8),
        ctx.levels,
        X_raw,
        obs,
        ctx.med,
        ctx.q,
    )
    bad = ~np.isfinite(Y)
    if bad.any():
        Y[bad] = R0[bad]
        Y[~np.isfinite(Y)] = 0.0
    assert Y.shape == X_raw.shape and np.isfinite(Y).all()
    same = Y.view(np.int64) == np.where(obs, X_raw, 0.0).view(np.int64)
    flags = (obs & ~same) | ~obs
    acc = np.asarray(accepted, bool)
    pp = np.asarray(p, np.float64)
    info = dict(
        by_type={k: int(v[0]) for k, v in counts.items()},
        by_type_cells={k: int(v[1]) for k, v in counts.items()},
        n_accepted=int(acc.sum()),
        n_applied=int((acc & (pp >= lo)).sum()),
        n_modified=int((obs & ~same).sum()),
        n_filled=int((~obs).sum()),
        missing_buckets=dict(names=list(BUCKET_NAMES), **mb),
    )
    return Y, flags, info
