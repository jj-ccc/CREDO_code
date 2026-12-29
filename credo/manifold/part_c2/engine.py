import copy
import json
import os
import time

import numpy as np


def flank_median(r, W):
    """per channel median of the flank [t-W-8, t-9] U [t+9, t+W+8] (the cell and its +-8 neighbours excluded)"""
    from scipy.ndimage import median_filter

    fp = np.ones(2 * W + 17, bool)
    fp[W : W + 17] = False
    out = np.empty_like(r)
    for c in range(r.shape[1]):
        out[:, c] = median_filter(r[:, c], footprint=fp, mode="nearest")
    return out


def stair_levels(ctx, stair, min_run=8):

    from .segment import _zero_grad_runs

    lev, floor = {}, np.full(ctx.C, np.nan)
    for c in np.flatnonzero(np.asarray(stair, bool)):
        x = np.asarray(ctx.X[:, c], np.float64)
        xo = np.ascontiguousarray(ctx.obs[:, c] & np.isfinite(x))
        xx = np.ascontiguousarray(np.where(xo, x, 0.0))
        st, en = _zero_grad_runs(xx, xo, min_run)
        if len(st) == 0:
            continue
        v = np.unique(xx[np.asarray(st)])
        lev[int(c)] = v
        if v.size >= 2:
            floor[c] = 0.1 * float(np.median(np.diff(v)))
    return lev, floor


def snap(g, lev):
    """g (T,C) with the staircase channels in lev snapped to the nearest plateau value (NaN kept)"""
    g = np.array(g, np.float64, copy=True)
    for c, v in lev.items():
        col = g[:, c]
        ok = np.isfinite(col)
        i = (
            np.clip(np.searchsorted(v, col[ok]), 1, max(v.size - 1, 1))
            if v.size > 1
            else np.zeros(int(ok.sum()), int)
        )
        if v.size > 1:
            lo, hi = v[i - 1], v[i]
            col[ok] = np.where(np.abs(col[ok] - lo) <= np.abs(hi - col[ok]), lo, hi)
        else:
            col[ok] = v[0]
        g[:, c] = col
    return g


def residuals(
    ctx,
    xw,
    g_blk,
    g_loc,
    stats_fn=None,
    scale_mode="spec",
    floor=None,
    cand_kw=None,
    trust=None,
    mad_all=False,
):

    from .scale import local_scale, flank_rho
    from .scan import candidate_regions

    obs = ctx.obs
    r_blk = np.where(obs, xw - g_blk, 0.0)
    r_loc = np.where(obs, xw - g_loc, 0.0)
    if scale_mode == "centred":
        rb_s, rl_s = r_blk - flank_median(r_blk, 512), r_loc - flank_median(r_loc, 256)
    else:
        rb_s, rl_s = r_blk, r_loc
    cand = None
    info = {} if trust is not None else None
    for _ in range(2):
        s_blk = local_scale(rb_s, obs, 512, cand=cand, trust=trust, info=info, mad_all=mad_all)
        s_loc = local_scale(rl_s, obs, 256, cand=cand, trust=trust, info=info, mad_all=mad_all)
        if floor is not None and np.isfinite(floor).any():
            fl = np.where(np.isfinite(floor), floor, 0.0)[None, :]
            s_blk, s_loc = np.maximum(s_blk, fl), np.maximum(s_loc, fl)
        z_blk, z_loc = r_blk / s_blk, r_loc / s_loc
        rho = flank_rho(z_blk, obs, 512, cand=cand)
        if cand is None:
            cand = candidate_regions(z_blk, z_loc, rho, obs, stats_fn, **(cand_kw or {}))
    R = dict(
        r_blk=r_blk, r_loc=r_loc, s_blk=s_blk, s_loc=s_loc, z_blk=z_blk, z_loc=z_loc, rho=rho, cand=cand
    )
    if info is not None:
        R["n_mad"] = int(info.get("n_mad", 0))
    return R


STAIR_MODES = ("generic", "A", "B", "AB")
TYPE_ALIAS = {
    "flat": ("stuck",),
    "step": ("level", "gain"),
    "noise_burst": ("noise",),
}


def per_channel_modes(spc, C, default):

    if isinstance(spc, dict):
        out = [default] * C
        for k, v in spc.items():
            if v is not None and 0 <= int(k) < C:
                out[int(k)] = str(v)
    else:
        spc = list(spc)
        assert len(spc) == C, "stair_per_channel list must have one entry per channel"
        out = [default if v is None else str(v) for v in spc]
    bad = sorted(set(out) - set(STAIR_MODES))
    assert not bad, f"stair_per_channel: unknown mode(s) {bad}"
    return out


def type_odds_table(top, C):

    items = enumerate(top) if isinstance(top, (list, tuple)) else top.items()
    out = {}
    for k, d in items:
        if not d or not (0 <= int(k) < C):
            continue
        m = {}
        for ty, v in d.items():
            for t2 in TYPE_ALIAS.get(str(ty), (str(ty),)):
                m[t2] = m.get(t2, 1.0) * float(v)
        out[int(k)] = m
    return out


def system_event_times(ctx, xw, segs, stair, w=2, frac=0.3, min_ch=3):

    T, C = xw.shape
    bnd = np.zeros((T + 1, C), bool)
    for sg in segs:
        bnd[int(sg.s), sg.c] = True
        bnd[min(int(sg.e), T), sg.c] = True
    if stair is not None:
        for c in np.flatnonzero(np.asarray(stair, bool)):
            o = ctx.obs[:, c] & np.isfinite(xw[:, c])
            idx = np.flatnonzero(o)
            if idx.size > 1:
                ch = np.flatnonzero(np.diff(xw[idx, c]) != 0)
                bnd[idx[ch + 1], c] = True
    bnd = bnd[:T]
    cs = np.vstack([np.zeros((1, C), np.int64), np.cumsum(bnd, 0)])
    lo = np.clip(np.arange(T) - int(w), 0, T)
    hi = np.clip(np.arange(T) + int(w) + 1, 0, T)
    has = (cs[hi] - cs[lo]) > 0
    thr = max(float(min_ch), float(frac) * C)
    return has.sum(1) >= thr


def refine_segment(ctx, xw, g_fill, sg, W=32):

    c, s, e = int(sg.c), int(sg.s), int(sg.e)
    T = xw.shape[0]
    lo, hi = max(0, s - W), min(T, e + W)
    o = np.asarray(ctx.obs[lo:hi, c], bool) & np.isfinite(xw[lo:hi, c]) & np.isfinite(g_fill[lo:hi, c])
    if o.sum() < 4:
        return s, e
    r = np.where(o, xw[lo:hi, c] - g_fill[lo:hi, c], 0.0)
    w = o.astype(np.float64)
    t = np.arange(hi - lo, dtype=np.float64)
    if sg.type == "gain":
        g_raw = np.where(o, g_fill[lo:hi, c] * float(ctx.q[c]) + float(ctx.med[c]), 0.0)
        u = g_raw / float(ctx.q[c])  # r = a u  (x_raw = (1 + a) g_raw)
    else:
        u = None
    P0 = lambda a: np.concatenate([[0.0], np.cumsum(a)])
    Sw, Sr, Srr = P0(w), P0(r), P0(r * r)
    Stot_rr = Srr[-1]
    ss = np.arange(max(lo, s - W), min(s + W, e - 1) + 1) - lo
    ee = np.arange(max(s + 1, e - W), min(hi, e + W) + 1) - lo
    S, E = np.meshgrid(ss, ee, indexing="ij")
    ok = E - S >= 2
    n = Sw[E] - Sw[S]
    sr = Sr[E] - Sr[S]
    srr = Srr[E] - Srr[S]
    if sg.type == "level":
        rss_in = srr - np.divide(sr * sr, n, out=np.zeros_like(n), where=n > 0)
    elif sg.type == "ramp":
        St, Stt, Str = P0(w * t), P0(w * t * t), P0(r * t)
        st, stt, strr = St[E] - St[S], Stt[E] - Stt[S], Str[E] - Str[S]
        den = n * stt - st * st
        b = np.divide(n * strr - st * sr, den, out=np.zeros_like(n), where=np.abs(den) > 1e-12)
        a = np.divide(sr - b * st, n, out=np.zeros_like(n), where=n > 0)
        rss_in = srr - a * sr - b * strr
    else:
        Su, Suu, Sru = P0(w * u), P0(w * u * u), P0(r * u)
        suu, sru = Suu[E] - Suu[S], Sru[E] - Sru[S]
        rss_in = srr - np.divide(sru * sru, suu, out=np.zeros_like(n), where=suu > 0)
    cost = np.maximum(rss_in, 0.0) + (Stot_rr - srr)
    cost = np.where(ok & (n >= 2), cost, np.inf)
    k = np.unravel_index(int(np.argmin(cost)), cost.shape)
    if not np.isfinite(cost[k]):
        return s, e
    return int(S[k] + lo), int(E[k] + lo)


def _anchor_null_lfdr(segs, ctx, Z):

    from ..part_a.lfdr import local_fdr

    va = ctx.val_anchor
    frac = np.array([va[s.s : s.e, s.c].mean() for s in segs]) if segs else np.zeros(0)
    types = np.array([s.type for s in segs])
    lf = np.ones(len(segs))
    fin = np.isfinite(Z)
    for ty in set(types):
        m = (types == ty) & fin
        nul = Z[m & (frac >= 0.5)]
        if nul.size < 20:
            nul = Z[fin & (frac >= 0.5)]
        if m.any() and nul.size >= 5:
            lf[m] = np.minimum(1.0, local_fdr(np.abs(Z[m]), null_values=np.abs(nul)))
    lf[~fin] = 0.0  # stuck: p = 1
    return lf


def clean_v2(
    ctx,
    g_blk,
    g_loc,
    M0,
    stair,
    R0,
    preds,
    alpha=0.02,
    rho_peel=0.3,
    meta=None,
    art=None,
    tag="main",
    anchor_null=False,
    mask_peel=False,
    scale_mode="spec",
    stair_mode=None,
    odds_fn=None,
    diag=None,
    writeback="soft",
    bypass_spike=False,
    bypass_noise=False,
    drop_types=(),
    snap_stuck=False,
    bypass_overlap="lfdr",
    spike_both=False,
    noise_band=False,
    bypass_stair=False,
    fill_fn=None,
    fill_types=None,
    pred_select=False,
    stair_return_b=False,
    sys_event=None,
    xfit_confirm=False,
    null_long_share=False,
    wb_lo=0.2,
    cand_wide=False,
    pen_half=False,
    refine_bounds=False,
    null_t_nu=None,
    t1_scale=False,
    t3_spike=False,
    stair_per_channel=None,
    type_odds_per_channel=None,
    judges=None,
    q1_only_missing=False,
    judges_path=None,
    m1_fill_visible=False,
    m1_fill_keep_zg=False,
    m1_fill_keep_touch=False,
    m1_fill_touch_rows=False,
    type_gate=False,
    refine=None,
    noise_wb=None,
    noise_wb_var=None,
    s3_rowsoft=None,
    s3_rowfill=None,
    s3_disc_guard=False,
    s3_rowsplit=None,
    m1_keep_lfdr=None,
    m1_keep_pm=0,
    s5_noise=None,
    c_ecg=None,
    d_rows=None,
    d_fill=None,
    nat_veto=None,
    nat_stuck=None,
    nat_illegal=None,
    scale_detect=None,
):

    from .segment import segment_all, stair_mode_of
    from .null import posterior, accept
    from .writeback import full_correction2, finish2

    meta = {} if meta is None else meta
    t0 = time.time()
    stair_mode = stair_mode_of(stair_mode)
    from . import writeback as _wb

    _wb.NOISE_BAND = bool(noise_band)
    _wb.NOISE_WB = None
    from ..part_c import writeback as _pcw

    _pcw.DISC_GUARD = bool(s3_disc_guard)
    from . import null as _null

    _null.LONG_SHARE = bool(null_long_share)
    _null.T_NU = _null.parse_nu(null_t_nu)
    from . import segment as _seg

    _seg.PEN_HALF = bool(pen_half)
    cand_kw = dict(windows=(16, 64, 256, 1024), sum_thr=2.5) if cand_wide else None
    sel_info, stc = None, None
    v38 = {}
    trust = None
    fz, fz_fail, v41 = None, None, {}
    if judges:
        from .fusion import Fusion, parse as _fparse

        fz = Fusion(
            _fparse(judges),
            judges_path or (os.path.join(art, "judges.npz") if art else None),
            ctx.T,
            ctx.C,
        )
        v41.update(fz.describe())
        if (
            odds_fn is not None and fz.w8 != 1.0
        ):  # J8 = the A6 multiplier raised to w_J8 (1 = v3, 0 = removed)
            _of8 = odds_fn
            odds_fn = (
                None
                if fz.w8 == 0
                else (lambda sub, _f=_of8, w=fz.w8: np.asarray(_f(sub), np.float64).ravel() ** w)
            )
    if q1_only_missing:
        v41["q1_only_missing"] = True
    nv = None
    if nat_veto:
        from .natural_event import nat_veto_setup as _nv_setup

        nv = _nv_setup(nat_veto, ctx, art)
    row_only = bool(fz is not None and fz.cfg.get("row_only"))
    rf = rf_ok = None
    if refine and not (q1_only_missing or row_only):
        from .refine import Refine, parse as _rparse
        from .pullback import judges_path as _jpath

        rf = Refine(_rparse(refine), judges_path or _jpath(None, art), ctx.T, ctx.C)
        v41["refine"] = rf.info
    assert not row_only or fz.cfg["row"], "judges.row_only needs judges.row"
    if t1_scale or t3_spike:
        assert getattr(ctx, "pi", None) is not None, "V38 T1 / T3 need ctx.pi"
        trust = np.asarray(ctx.obs, bool) & (np.asarray(ctx.pi) >= 0.5)
        v38.update(
            t1_scale=(t1_scale if t1_scale == "all" else bool(t1_scale)),
            t3_spike=bool(t3_spike),
            trusted_frac=float(trust[ctx.obs].mean()) if ctx.obs.any() else 0.0,
        )
    smodes = None
    if stair_per_channel is not None:
        smodes = per_channel_modes(stair_per_channel, ctx.C, stair_mode)
        st_on = np.zeros(ctx.C, bool) if stair is None else np.asarray(stair, bool)
        v38["stair_modes"] = {str(c): smodes[c] for c in np.flatnonzero(st_on)}
    if type_odds_per_channel:
        tom = type_odds_table(type_odds_per_channel, ctx.C)
        v38["type_odds"] = {str(c): v for c, v in tom.items()}
        _of0 = odds_fn

        def odds_fn(sub, _of0=_of0, tom=tom):
            m = np.ones(len(sub)) if _of0 is None else np.array(_of0(sub), np.float64).ravel()
            for i, sg in enumerate(sub):
                d = tom.get(int(sg.c))
                if d:
                    m[i] *= d.get(sg.type, 1.0)
            return m

    if pred_select:
        from .fill import int_masked, stair_set, choose_residual

        stc = stair_set(ctx, stair)
        ib = int_masked(ctx.X, ctx.obs, M0, stc, "blk")
        il = int_masked(ctx.X, ctx.obs, M0, stc, "loc")
        use_b, info_b = choose_residual(ctx, ctx.X, g_blk, ib, M0, stc)
        use_l, info_l = choose_residual(ctx, ctx.X, g_loc, il, M0, stc)
        g_blk, g_loc = np.where(use_b[None], ib, g_blk), np.where(use_l[None], il, g_loc)
        sel_info = dict(
            blk_int=np.flatnonzero(use_b).tolist(),
            loc_int=np.flatnonzero(use_l).tolist(),
            blk=info_b,
            loc=info_l,
        )
        _p0 = preds

        def preds(Xs, Mm, _p0=_p0, use_b=use_b, use_l=use_l):
            gb, gl = _p0(Xs, Mm)
            if use_b.any():
                gb = np.where(use_b[None], int_masked(Xs, ctx.obs, Mm, stc, "blk"), gb)
            if use_l.any():
                gl = np.where(use_l[None], int_masked(Xs, ctx.obs, Mm, stc, "loc"), gl)
            return gb, gl

    floor, lev = None, None
    stair_b = stair
    if smodes is not None and stair is not None:
        stair_b = np.asarray(stair, bool) & np.array([m in ("B", "AB") for m in smodes])
    if (smodes is not None or stair_mode in ("B", "AB")) and stair_b is not None and np.any(stair_b):
        lev, floor = stair_levels(ctx, stair_b)
        g_blk, g_loc = snap(g_blk, lev), snap(g_loc, lev)
        _pf = preds
        preds = lambda Xs, Mm: tuple(snap(g, lev) for g in _pf(Xs, Mm))
    xw, xw_raw, M = ctx.X.copy(), ctx.X_raw.copy(), M0.copy()
    n_obs = int(ctx.obs.sum())
    folds = sorted(set(int(f) for f in np.unique(ctx.fold)))
    peeled, rounds, prev_acc = [], [], set()
    if q1_only_missing or row_only:
        R = dict(
            cand=np.zeros(ctx.X.shape, bool),
            s_blk=np.full(ctx.X.shape, np.nan),
            s_loc=np.full(ctx.X.shape, np.nan),
        )
        segs, lfdr, p, acc, ginfo = [], np.ones(0), np.zeros(0), np.zeros(0, bool), {}
    for rnd in range(0 if (q1_only_missing or row_only) else (5 if rho_peel < 1.0 else 1)):
        cw = copy.copy(ctx)
        cw.X, cw.X_raw = xw, xw_raw
        R = residuals(
            cw,
            xw,
            g_blk,
            g_loc,
            stair,
            scale_mode=scale_mode,
            floor=floor,
            cand_kw=cand_kw,
            trust=(trust if t1_scale else None),
            mad_all=(t1_scale == "all"),
        )
        segs = segment_all(
            cw,
            xw,
            g_blk,
            g_loc,
            R["z_blk"],
            R["z_loc"],
            R["s_blk"],
            R["s_loc"],
            R["rho"],
            R["cand"],
            stair,
            split_folds=True,
            stair_mode=(smodes if smodes is not None else stair_mode),
            drop_types=tuple(drop_types or ()),
            snap_stuck=bool(snap_stuck),
            spike_both=bool(spike_both),
            trust=(trust if t3_spike else None),
        )  # round 1: nulls per scoring fold -> segments inside fold blocks
        if stair_return_b and stair is not None and np.any(stair):
            from .segment import stair_return, stair_quantum

            keep_s, qz = [], {}
            for sg in segs:
                if stair[sg.c] and sg.type != "spike":
                    if sg.c not in qz:
                        xo_c = np.ascontiguousarray(cw.obs[:, sg.c] & np.isfinite(xw[:, sg.c]))
                        qz[sg.c] = (np.ascontiguousarray(np.where(xo_c, xw[:, sg.c], 0.0)), xo_c)
                        qz[sg.c] += (stair_quantum(*qz[sg.c]),)
                    xx_c, xo_c, q_c = qz[sg.c]
                    if not stair_return(xx_c, xo_c, int(sg.s), int(sg.e), q_c)[0]:
                        continue
                keep_s.append(sg)
            segs = keep_s
        if bypass_spike or bypass_noise:
            from .bypass import spike_bypass, noise_bypass

            if bypass_spike:
                segs = segs + spike_bypass(
                    cw,
                    xw,
                    R["z_loc"],
                    stair,
                    (smodes if smodes is not None else stair_mode),
                    include_stair=bool(bypass_stair),
                    trust=(trust if t3_spike else None),
                )
            if bypass_noise:
                segs = segs + noise_bypass(cw, xw, R["z_loc"], stair)
            segs.sort(key=lambda sg: (sg.c, sg.s))
        if fz is not None and fz.cfg["union"]:
            segs = segs + fz.union_candidates(
                cw, xw, g_blk, R, segs, stair, (smodes if smodes is not None else stair_mode)
            )
            segs.sort(key=lambda sg: (sg.c, sg.s))
        lfdr = np.ones(len(segs))
        p = np.zeros(len(segs))
        ginfo = {}
        if anchor_null:
            Z = np.array([s.Z for s in segs], np.float64)
            lfdr = _anchor_null_lfdr(segs, ctx, Z)
            p = 1.0 - lfdr
        elif _null.T_NU is not None:
            if segs:
                lfdr, p, gi = posterior(
                    segs, R["z_loc"], ctx.obs, odds_mult=(odds_fn(segs) if odds_fn is not None else None)
                )
                ginfo["all"] = gi
        else:
            for f in folds:  # round 1: empirical nulls estimated per scoring fold (spec, C6 note)
                idx = [i for i, s in enumerate(segs) if int(ctx.fold[s.s]) == f]
                if not idx:
                    continue
                sub = [segs[i] for i in idx]
                lf, pp, gi = posterior(
                    sub,
                    np.where(ctx.fold[:, None] == f, R["z_loc"], np.nan),
                    ctx.obs & (ctx.fold[:, None] == f),
                    odds_mult=(odds_fn(sub) if odds_fn is not None else None),
                )
                lfdr[idx], p[idx] = lf, pp
                ginfo[f] = gi
        lf1 = np.array(lfdr, np.float64, copy=True) if rf is not None else None
        if fz is not None:
            lfdr, p, fz_fail, v41["fuse"] = fz.fuse(segs, lfdr, p)
            if fz.cfg["union"]:
                v41["union"] = int(
                    sum(1 for sg in segs if isinstance(sg.params, dict) and sg.params.get("union"))
                )
        if bypass_spike or bypass_noise:
            from .bypass import resolve_overlaps

            resolve_overlaps(segs, lfdr, p, R["z_loc"], ctx.obs, mode=bypass_overlap)
        if sys_event:
            ev = system_event_times(cw, xw, segs, stair, *sys_event)
            for i, sg in enumerate(segs):
                if ev[int(sg.s)] or ev[int(sg.e) - 1]:
                    lfdr[i], p[i] = 1.0, 0.0
        if xfit_confirm and getattr(ctx, "pi", None) is not None:
            pi1 = np.asarray(ctx.pi)
            for i, sg in enumerate(segs):
                if lfdr[i] < 1.0:
                    o = ctx.obs[sg.s : sg.e, sg.c]
                    v = pi1[sg.s : sg.e, sg.c][o] if o.any() else pi1[sg.s : sg.e, sg.c]
                    if not (v.size and np.mean(v < 0.5) >= 0.5):
                        lfdr[i], p[i] = 1.0, 0.0
        acc = accept(segs, lfdr, n_obs, alpha)
        if fz_fail is not None:
            acc &= ~fz_fail
        if type_gate:
            from .gate import apply as _gate

            acc = _gate(segs, acc, lfdr, p, type_odds_per_channel, ctx.C)
        if rf is not None:
            acc = rf_ok = rf.ok(segs, lf1, p, acc, ctx.obs)
        if nv is not None:
            acc = nv.apply(segs, acc)
        keys = {(s.c, s.s, s.e, s.type) for s, a in zip(segs, acc) if a}
        est_fmr = float(sum(l * (s.e - s.s) for s, l, a in zip(segs, lfdr, acc) if a) / max(n_obs, 1))
        rounds.append(dict(round=rnd, n_segments=len(segs), n_accepted=int(acc.sum()), est_fmr=est_fmr))
        if rho_peel >= 1.0 or rnd == 4 or not (keys - prev_acc):
            break
        prev_acc |= keys
        done = {(a.c, a.s, a.e) for a, _ in peeled}
        order = [i for i in np.argsort(-p) if acc[i] and (segs[i].c, segs[i].s, segs[i].e) not in done]
        sel = order[: int(np.ceil(rho_peel * int(acc.sum())))]
        if not sel:
            break
        for i in sel:
            s = segs[i]
            if mask_peel:
                M[s.s : s.e, s.c] = True
            else:
                xt = full_correction2(s, cw, g_blk, g_loc, R["r_blk"], R["cand"])
                xo = xw_raw[s.s : s.e, s.c]
                pj = float(p[i])
                v = xo if pj < 0.2 else (xt if pj > 0.8 else xo - pj * (xo - xt))
                ok = np.isfinite(xo) & np.isfinite(v)
                seg_raw = xw_raw[s.s : s.e, s.c].copy()
                seg_raw[ok] = v[ok]
                xw_raw[s.s : s.e, s.c] = seg_raw
                xw[s.s : s.e, s.c] = np.where(
                    np.isfinite(seg_raw), (seg_raw - ctx.med[s.c]) / ctx.q[s.c], np.nan
                )
            peeled.append((s, float(p[i])))
        g_blk, g_loc = preds(xw, M)
    cw = copy.copy(ctx)
    cw.X, cw.X_raw = xw, xw_raw
    if diag is not None:
        diag.update(cand=R["cand"], s_loc=R["s_loc"], s_blk=R["s_blk"])
    rws = None
    if fz is not None and fz.cfg["row"] and not q1_only_missing:
        from .fusion import joint_accept
        from .null import seg_obs

        if s3_rowsplit and fz.row_lfdr is not None and fz.cfg.get("row_thr") is not None:
            from .s3_trackA import split_runs as _s3split

            fz.row_segs = _s3split(
                fz.row_lfdr, fz.cfg["row_thr"], fz.cfg.get("row_max_len", 3), s3_rowsplit
            )
        rs, re_, rlf, rL = fz.rows(ctx.obs)
        Ls = np.array([seg_obs(sg) for sg in segs], np.float64)
        acc, racc = joint_accept(
            Ls, lfdr, rL, rlf, n_obs, alpha if fz.cfg.get("row_alpha") is None else fz.cfg["row_alpha"]
        )
        if fz_fail is not None:
            acc &= ~fz_fail
        if type_gate:
            from .gate import apply as _gate

            acc = _gate(segs, acc, lfdr, p, type_odds_per_channel, ctx.C)
        if rf is not None:
            acc, racc = acc & rf_ok, racc & rf.rows_ok(rs, re_, rlf)
        if nv is not None:
            acc = nv.apply(segs, acc)
        rws = (rs[racc], re_[racc], 1.0 - rlf[racc])
        if d_rows and row_only:
            from .trackA_fill import rows_adjust as _drows

            rws, v41["d_rows"] = _drows(d_rows, ctx, xw, rws, int(fz.cfg.get("row_max_len", 3)), fz)
        lf_ = np.where(np.isfinite(lfdr), lfdr, 1.0)
        v41["rows"] = dict(
            n=int(rs.size),
            n_accepted=int(racc.sum()),
            cells=int(rL[racc].sum()),
            n_seg_accepted=int(acc.sum()),
            est_fmr=float((np.sum(lf_[acc] * Ls[acc]) + np.sum(rlf[racc] * rL[racc])) / max(n_obs, 1)),
        )
    if s5_noise:
        from .s5_noise import pre_fill as _s5_pre

        segs, lfdr, p, acc, v41["s5_noise"] = _s5_pre(
            s5_noise, ctx, xw, g_blk, M, segs, lfdr, p, acc, q1_only_missing, art, alpha, g_loc=g_loc
        )
    g_fill = g_fill_val = None
    if fill_fn is not None:
        hid = np.array(M, bool, copy=True)
        if m1_fill_visible:
            from .m1mask import fill_hidden

            hid = fill_hidden(
                hid,
                M0,
                ctx.obs,
                peeled,
                getattr(ctx, "pi", None),
                m1_fill_keep_zg,
                (segs, acc, rws if m1_fill_touch_rows else None) if m1_fill_keep_touch else None,
            )
            if m1_keep_lfdr is not None or m1_keep_pm:
                from .s6_stuck_mis import m1_keep

                hid = m1_keep(hid, M0, ctx.obs, segs, lfdr, acc, peeled, rws, m1_keep_lfdr, m1_keep_pm)
        for s, a in zip(segs, acc):
            if a:
                hid[s.s : s.e, s.c] = True
        if rws is not None:
            for a_, b_ in zip(rws[0].tolist(), rws[1].tolist()):
                hid[a_:b_, :] = True
        sn = (lambda g: snap(g, lev)) if lev else (lambda g: g)
        if pred_select:
            from ..seeds import seed_of
            from .fill import choose_fill, apply_fill_choice, int_predict

            fch, finfo = choose_fill(
                ctx, xw, hid, fill_fn, stc, np.random.default_rng(seed_of(ctx.run_id, "l2_fill", 0))
            )
            sel_info.update(
                fill_int={
                    str(c): np.flatnonzero(fch[c]).tolist() for c in range(fch.shape[0]) if fch[c].any()
                },
                fill=finfo,
            )
            ff = lambda H: apply_fill_choice(
                fill_fn(xw, H), int_predict(xw, H, ctx.obs, {c: None for c in stc}), H, fch
            )
        else:
            ff = lambda H: fill_fn(xw, H)
        if (
            rf is not None
            and not row_only
            and not pred_select
            and hasattr(fill_fn, "select")
            and hasattr(fill_fn, "last")
        ):
            g_fill, g_fill_val = rf.fill(fill_fn, xw, hid, ctx.obs, segs, acc, rws, sn)
        elif row_only and not pred_select and hasattr(fill_fn, "select") and hasattr(fill_fn, "last"):
            g_sel = ff(hid)
            rowm = np.zeros(ctx.T, bool)
            if rws is not None:
                for a_, b_ in zip(rws[0].tolist(), rws[1].tolist()):
                    rowm[a_:b_] = True
            g_fill = sn(
                np.where(
                    rowm[:, None] & np.asarray(ctx.obs, bool),
                    g_sel,
                    np.asarray(fill_fn.last["fill"], np.float64),
                )
            )
            g_fill_val = lambda H: sn(fill_fn.fill_fn(xw, hid | H))
        else:
            g_fill = sn(ff(hid))
            g_fill_val = lambda H: sn(ff(hid | H))
        if d_fill and row_only and rws is not None and len(rws[0]):
            from .trackA_fill import engine_rows_d as _drowsf

            g_fill, rws, v41["d_fill"] = _drowsf(
                d_fill, s3_rowfill, s3_rowsoft, ctx, xw, hid, rws, g_fill, ff, fill_fn, sn, M0, fz
            )
        elif (s3_rowfill or s3_rowsoft) and rws is not None and len(rws[0]):
            from .s3_trackA import engine_rows as _s3rows

            g_fill, rws, v41["s3"] = _s3rows(
                s3_rowfill, s3_rowsoft, ctx, xw, hid, rws, g_fill, ff, fill_fn, sn, M0, fz
            )
    n_refined = 0
    if refine_bounds and g_fill is not None:
        segs = list(segs)
        for i, sg in enumerate(segs):
            if acc[i] and p[i] >= float(wb_lo) and sg.type in ("level", "ramp", "gain"):
                P = sg.params if isinstance(sg.params, dict) else {}
                if P.get("plateau_raw") is not None or P.get("snapB") or P.get("bypass"):
                    continue
                s2, e2 = refine_segment(cw, xw, g_fill, sg)
                if (s2, e2) != (int(sg.s), int(sg.e)):
                    segs[i] = sg._replace(s=s2, e=e2)
                    n_refined += 1
    segs_f, p_f, acc_f = segs, p, acc
    if rws is not None and len(rws[0]):
        rsg, rp = fz.row_segments(ctx.obs, *rws)
        if nv is not None and nv.cfg.get("rows"):
            rsg, rp = nv.rows(rsg, rp)
        segs_f, p_f, acc_f = (
            list(segs) + rsg,
            np.concatenate([p, rp]),
            np.concatenate([acc, np.ones(len(rsg), bool)]),
        )
    if noise_wb:
        from .noisewb import setup as _nwb_setup
        from ..seeds import seed_of as _so

        v41["noise_wb"] = _nwb_setup(
            noise_wb,
            noise_wb_var,
            cw,
            xw,
            segs_f,
            p_f,
            acc_f,
            float(wb_lo),
            (hid if fill_fn is not None else None),
            g_fill,
            g_fill_val,
            stair,
            np.random.default_rng(_so(ctx.run_id, "v46_noise_wb", 0)),
        )
    if s5_noise:
        from .s5_noise import setup_wb as _s5_wb

        segs_f, p_f, acc_f, v41["s5_noise"] = _s5_wb(
            s5_noise,
            cw,
            segs_f,
            p_f,
            acc_f,
            float(wb_lo),
            (hid if fill_fn is not None else None),
            g_fill,
            v41.get("s5_noise", {}),
            g_fill_val,
        )
    Y, flags, info = finish2(
        cw,
        segs_f,
        p_f,
        acc_f,
        g_blk,
        g_loc,
        R["cand"],
        R0,
        ctx.val_anchor,
        hard=(writeback == "hard"),
        g_fill=g_fill,
        g_fill_val=g_fill_val,
        fill_types=(set(fill_types) if fill_types else None),
        lo=float(wb_lo),
    )
    flags = flags | (ctx.obs & (Y != ctx.X_raw))
    if c_ecg:
        from .noise_ecg import ecg_hook as _c_ecg

        Y, flags, v41["c_ecg"] = _c_ecg(c_ecg, ctx, Y, flags, art, tag)
    if s5_noise:
        from .s5_noise import save_info as _s5_save

        _s5_save(art, tag, v41.get("s5_noise"))
    if (
        scale_detect
        and fill_fn is not None
        and isinstance(scale_detect, dict)
        and scale_detect.get("where") == "engine"
    ):
        from .scale_detect import run_engine as _sd

        Y, flags, v41["scale_detect"] = _sd(
            scale_detect,
            ctx,
            Y,
            flags,
            M0,
            g_blk,
            fill_fn,
            art,
            judges_path,
            segs,
            acc,
            rws,
            bool(q1_only_missing),
        )
    by_type = {}
    for s, a in zip(segs, acc):
        if a:
            by_type[s.type] = by_type.get(s.type, 0) + 1
    summ = dict(
        n_segments=len(segs),
        n_accepted=int(acc.sum()),
        by_type_accepted=by_type,
        rounds=rounds,
        n_peeled=len(peeled),
        est_fmr=rounds[-1]["est_fmr"] if rounds else 0.0,
        modified_frac=float(flags[ctx.obs].mean()),
        null_groups={str(k): v for k, v in ginfo.items()},
        seconds=round(time.time() - t0, 1),
        scale_median={
            "s_blk": float(np.median(R["s_blk"][ctx.obs])),
            "s_loc": float(np.median(R["s_loc"][ctx.obs])),
        },
        pred_select=sel_info,
        n_refined=n_refined,
    )
    if nv is not None:
        v41["nat_veto"] = nv.info()
    if v41:
        summ["v41"] = v41
    if v38:
        if "n_mad" in R:
            v38["t1_mad_frac"] = float(R["n_mad"]) / max(
                4 * R["s_loc"].size, 1
            )  # final round, 2 passes x 2 scales
        summ["v38"] = v38
    if art and tag != "main":
        json.dump(
            [
                dict(
                    c=int(s.c),
                    s=int(s.s),
                    e=int(s.e),
                    type=s.type,
                    lfdr=float(l),
                    p=float(pp),
                    accepted=bool(a),
                )
                for s, l, pp, a in zip(segs, lfdr, p, acc)
            ],
            open(os.path.join(art, f"segments_{tag}.json"), "w"),
        )
    if tag == "main":
        meta.update(summ)
        if art:
            json.dump(
                [
                    dict(
                        c=int(s.c),
                        s=int(s.s),
                        e=int(s.e),
                        type=s.type,
                        Z=float(s.Z) if np.isfinite(s.Z) else 1e9,
                        lfdr=float(l),
                        p=float(pp),
                        accepted=bool(a),
                    )
                    for s, l, pp, a in zip(segs, lfdr, p, acc)
                ],
                open(os.path.join(art, "segments_v2.json"), "w"),
            )
            np.save(os.path.join(art, "g_blk.npy"), g_blk.astype(np.float32))
            np.save(os.path.join(art, "g_loc.npy"), g_loc.astype(np.float32))
    return dict(
        Y=Y,
        flags=flags,
        summary=summ,
        segs=segs,
        p=p,
        acc=acc,
        lfdr=lfdr,
        R=R,
        g_blk=g_blk,
        g_loc=g_loc,
        peeled=peeled,
    )
