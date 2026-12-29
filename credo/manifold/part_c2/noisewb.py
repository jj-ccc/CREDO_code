import numpy as np

from .fill import FILL_EDGES, MIN_HOLES, _pool_key, carve_holes, int_predict, run_lengths, stair_set
from .pullback import RANGES

MODES = ("fill", "shrink_fill", "shrink_interp")
VARS = ("holes", "flank", "diff", "diff_rob")


def _dvar(x, idx, robust=False):
    """variance of first differences of x over consecutive pairs of the sorted index array idx (NaN: < 8 pairs)"""
    idx = np.asarray(idx)
    if idx.size < 3:
        return np.nan
    d = np.diff(x[idx])[np.diff(idx) == 1]
    d = d[np.isfinite(d)]
    if d.size < 8:
        return np.nan
    if robust:
        return float((1.4826 * np.median(np.abs(d - np.median(d)))) ** 2)
    return float(np.mean(d**2))


def _bucket(L):
    return np.clip(np.searchsorted(FILL_EDGES, np.asarray(L), side="right") - 1, 0, 3)


def hole_sse(ctx, xw, hid, g_fill_val, stc, need_lin, rng):
    """per (channel, bucket): SSE of g^fill (and lin) on carved validation-anchor holes (target with hid u holes hidden),
    number of hole cells and holes. Returns dict of (C,4) arrays."""
    obs = np.asarray(ctx.obs, bool)
    va = np.asarray(ctx.val_anchor, bool) & obs & ~hid & np.isfinite(xw)
    C = xw.shape[1]
    out = {k: np.zeros((C, 4)) for k in ("fill", "lin", "cells", "holes")}
    for k, (lo, hi) in enumerate(RANGES):
        Hk, holes = carve_holes(va, lo, hi, rng)
        if not holes:
            continue
        gf = np.asarray(g_fill_val(Hk), np.float64)
        gl = int_predict(xw, hid | Hk, obs, {c: None for c in stc}) if need_lin else None
        for c, a, b in holes:
            x = xw[a:b, c]
            out["fill"][c, k] += float(np.sum((x - gf[a:b, c]) ** 2))
            if gl is not None:
                out["lin"][c, k] += float(np.sum((x - gl[a:b, c]) ** 2))
            out["cells"][c, k] += b - a
            out["holes"][c, k] += 1
    return out


def _pooled(ctx, stc, H, arrs):
    """per (channel, bucket): the channel's own sums when it has >= MIN_HOLES holes, else its channel type's pooled sums
    (pool >= MIN_HOLES), else NaN. arrs: list of (C,4) sums -> list of (C,4) arrays; second value: source (C,4)
    """
    C = H.shape[0]
    keys = [_pool_key(ctx, c, stc) for c in range(C)]
    out = [np.full((C, 4), np.nan) for _ in arrs]
    src = np.full((C, 4), "none", object)
    for k in range(4):
        pool = {}
        for c in range(C):
            pool.setdefault(keys[c], []).append(c)
        for c in range(C):
            if H[c, k] >= MIN_HOLES:
                for o, a in zip(out, arrs):
                    o[c, k] = a[c, k]
                src[c, k] = "channel"
            else:
                m = pool[keys[c]]
                if H[m, k].sum() >= MIN_HOLES:
                    for o, a in zip(out, arrs):
                        o[c, k] = a[m, k].sum()
                    src[c, k] = "pooled"
    return out, src


def interp_v41(ctx, xw, hid, g_fill, tab, stc):
    """default interpolation target of 'shrink_interp' (v4.1 pullback_select over ['fill', 'lin']): (g (T,C), choice (C,4)
    0 = fill / 3 = lin, info). tab = hole_sse(..., need_lin=True)."""
    (sf, sl), src = _pooled(ctx, stc, tab["holes"], [tab["fill"], tab["lin"]])
    choice = np.where(np.isfinite(sf) & (sl < sf), 3, 0).astype(np.int8)
    g = np.array(g_fill, np.float64, copy=True)
    if (choice == 3).any():
        gl = int_predict(xw, hid, np.asarray(ctx.obs, bool), {c: None for c in stc})
        b = _bucket(run_lengths(hid))
        use = hid & (choice[np.arange(hid.shape[1])[None, :], b] == 3)
        g[use] = gl[use]
    return (
        g,
        choice,
        dict(
            lin_channel_buckets=int((choice == 3).sum()),
            source={s: int((src == s).sum()) for s in ("channel", "pooled", "none")},
        ),
    )


def _s2_selected():

    try:
        from . import pullback2 as _pb2
    except ImportError:
        return None
    try:
        return _pb2.selected()
    except Exception:
        return None


TARGETS = {"interp": interp_v41}  # pluggable default; S2's selector takes precedence when active (setup)


class NoiseWB:
    def __init__(self, mode, var, g, mse, hid, info):
        self.mode, self.var, self.g, self.mse = mode, var, g, mse
        self.rl = run_lengths(hid)
        self.st = info.setdefault(
            "applied", dict(n=0, cells=0, k_sum=0.0, k_gt_half=0, src={})
        )  # filled by correct()

    def clean_var(self, seg, ctx, r_blk, cand):
        c, s, e = int(seg.c), int(seg.s), int(seg.e)
        if self.var == "holes" and self.mse is not None:
            L = int(self.rl[s:e, c].max()) if self.rl[s:e, c].any() else e - s
            v = float(self.mse[c, int(_bucket(L))])
            if np.isfinite(v):
                return v, "holes"
        from .writeback import flank_cells

        ok_col = np.asarray(ctx.obs[:, c], bool) & np.isfinite(np.asarray(ctx.X_raw[:, c], np.float64))
        rfull = np.asarray(r_blk[:, c], np.float64)
        fidx, _r = flank_cells(
            s, e, ok_col & np.isfinite(rfull), None if cand is None else np.asarray(cand[:, c], bool)
        )
        if fidx.size < 16:
            return np.nan, "none"
        return float(np.mean(rfull[fidx] ** 2)), "flank"

    def noise_var(self, seg, ctx, cand):
        """'diff' / 'diff_rob': excess (noise) variance of the segment from first differences of the observed x (scaled):
        s_n^2 = max(0, v(dx)_segment - v(dx)_flank) / 2, flank = writeback.flank_cells (candidate cells excluded); v = mean
        square ('diff') or (1.4826 MAD)^2 ('diff_rob') over consecutive observed pairs. NaN when not estimable.
        """
        from .writeback import flank_cells

        c, s, e = int(seg.c), int(seg.s), int(seg.e)
        xc = np.asarray(ctx.X[:, c], np.float64)
        ok_col = np.asarray(ctx.obs[:, c], bool) & np.isfinite(xc)
        fidx, _r = flank_cells(s, e, ok_col, None if cand is None else np.asarray(cand[:, c], bool))
        sidx = np.arange(s, e)[ok_col[s:e]]
        vs, vf = _dvar(xc, sidx, self.var == "diff_rob"), _dvar(xc, fidx, self.var == "diff_rob")
        if not (np.isfinite(vs) and np.isfinite(vf)):
            return np.nan
        return max(0.0, 0.5 * (vs - vf))

    def correct(self, seg, ctx, r_blk, cand):
        """x_type of noise segment `seg` in RAW units (L,), NaN at unobserved cells"""
        c, s, e = int(seg.c), int(seg.s), int(seg.e)
        med, q = float(ctx.med[c]), float(ctx.q[c])
        xr = np.asarray(ctx.X_raw[s:e, c], np.float64)
        ok = np.asarray(ctx.obs[s:e, c], bool) & np.isfinite(xr)
        g = np.asarray(self.g[s:e, c], np.float64)
        gr = g * q + med
        if self.mode == "fill":
            out, k, sr2, se2, src = gr.copy(), 1.0, np.nan, np.nan, "fill"
        else:
            x = np.asarray(ctx.X[s:e, c], np.float64)
            okr = ok & np.isfinite(x) & np.isfinite(g)
            sr2 = float(np.mean((x[okr] - g[okr]) ** 2)) if okr.any() else 0.0
            if self.var in (
                "diff",
                "diff_rob",
            ):  # k = s_n^2 / s_r^2 (= (s_r^2 - s_e^2) / s_r^2 with s_e^2 = s_r^2 - s_n^2)
                sn2 = self.noise_var(seg, ctx, cand)
                se2, src = (sr2 - sn2, "diff") if np.isfinite(sn2) else (np.nan, "none")
            else:
                se2, src = self.clean_var(seg, ctx, r_blk, cand)
            k = float(np.clip((sr2 - se2) / sr2, 0.0, 1.0)) if (sr2 > 0 and np.isfinite(se2)) else 0.0
            out = xr - k * (xr - gr)
        out = np.where(np.isfinite(out), out, xr)
        out[~ok] = np.nan
        st = self.st
        st["n"] += 1
        st["cells"] += int(ok.sum())
        st["k_sum"] += k
        st["k_gt_half"] += int(k > 0.5)
        st["src"][src] = st["src"].get(src, 0) + 1
        return out


def setup(mode, var, ctx, xw, segs, p, acc, lo, hid, g_fill, g_fill_val, stair, rng):
    """engine.clean_v2 hook before finish2: sets writeback.NOISE_WB (None when no noise segment is written) and returns the
    summary dict (filled in during finish2)."""
    from . import writeback as _wb

    _wb.NOISE_WB = None
    assert mode in MODES, f"noise_wb: unknown {mode!r} (one of {MODES})"
    var = var or "holes"
    assert var in VARS, f"noise_wb_var: unknown {var!r} (one of {VARS})"
    info = dict(mode=mode, var=var)
    p, acc = np.asarray(p, np.float64), np.asarray(acc, bool)
    n = sum(1 for sg, a, pj in zip(segs, acc, p) if a and pj >= lo and sg.type == "noise")
    info["n_noise_segments"] = int(n)
    if n == 0:
        return info
    assert g_fill is not None and hid is not None, "noise_wb needs the completion forward (param fill)"
    hid = np.asarray(hid, bool)
    stc = stair_set(ctx, stair)
    g, mse = np.asarray(g_fill, np.float64), None
    g2 = _s2_selected() if mode == "shrink_interp" else None
    if g2 is not None:
        g = np.where(hid, np.asarray(g2, np.float64), g)
        info["interp"] = dict(source="s2_pullback2")
        if var == "holes":
            var = info["var"] = "flank"  # no hole table of S2's target here: in-sample flank variance
    elif mode != "fill" and (var == "holes" or mode == "shrink_interp"):
        tab = hole_sse(ctx, xw, hid, g_fill_val, stc, mode == "shrink_interp", rng)
        info["holes"] = int(tab["holes"].sum())
        if mode == "shrink_interp":
            g, choice, info["interp"] = TARGETS["interp"](ctx, xw, hid, g_fill, tab, stc)
            sse = np.where(choice == 3, tab["lin"], tab["fill"])
        else:
            sse = tab["fill"]
        # pooled per (channel, bucket): the chosen target's SSE / cells (pool = channels of the same type, own choice)
        (s_, n_), _src = _pooled(ctx, stc, tab["holes"], [sse, tab["cells"]])
        mse = np.divide(s_, n_, out=np.full(s_.shape, np.nan), where=np.isfinite(n_) & (n_ > 0))
    _wb.NOISE_WB = NoiseWB(mode, var, g, mse if var == "holes" else None, hid, info)
    return info
