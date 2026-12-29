import glob, json, os

import numpy as np
from numba import njit

from .noisewb import NoiseWB

LOCAL0 = 1024  # local-baseline half width (0 = the channel baseline)
TAU = np.array([0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 13.0, 20.0, 50.0, np.inf])
BLK, MINB, MAXB, WIN, CLIP = 8, 2, 1024, 64, 25.0
DEFAULTS = dict(
    detect=True,
    wb=True,
    est="diff",
    cap=0.8,
    target="fill",
    cand="win",
    win=32,
    thr="lfdr",
    stat=None,
    alpha=None,
    thr_mult=1.0,
    k=3.0,
    tau=3.0,
    local=1024,
    beta=3.0,
    variants=["e", "de"],
    judges=None,
    acc_seg=None,
    rel="",
    resid=None,
    oracle=None,
)


def cfg_of(p):
    c = dict(DEFAULTS)
    c.update(p if isinstance(p, dict) else {})
    return c


@njit(cache=True)
def _pelt(S, N, beta, minb, maxb, nmin):
    m = S.size - 1
    F = np.full(m + 1, np.inf)
    F[0] = -beta
    last = np.full(m + 1, -1, np.int64)
    R = np.empty(m + 1, np.int64)
    vals = np.empty(m + 1)
    R[0] = 0
    nR = 1
    for t in range(1, m + 1):
        best = np.inf
        arg = -1
        for i in range(nR):
            r = R[i]
            if t - r < minb or t - r > maxb or not np.isfinite(F[r]):
                vals[i] = np.inf
                continue
            n = N[t] - N[r]
            s = S[t] - S[r]
            c = n * np.log(max(s / n, 1e-300)) if n >= nmin else 0.0
            v = F[r] + c
            vals[i] = v
            if v + beta < best:
                best = v + beta
                arg = r
        F[t] = best
        last[t] = arg
        k = 0
        for i in range(nR):
            r = R[i]
            if t - r > maxb:
                continue
            if t - r < minb or vals[i] <= best:
                R[k] = r
                k += 1
        if np.isfinite(best):
            R[k] = t
            k += 1
        nR = k
    out = np.empty(m + 1, np.int64)
    n = 0
    t = m
    while t > 0 and last[t] >= 0:
        out[n] = t
        n += 1
        t = last[t]
    return out[:n][::-1]


def ysig(e, ok, v):
    """(T,) detection signal of a residual column: e^2 ('e') or (e_t - e_{t-1})^2 / 2 ('de'); validity mask"""
    if v == "de":
        d = np.r_[np.nan, np.diff(e)]
        okd = ok & np.r_[False, ok[:-1]]
        return np.where(okd, 0.5 * d * d, 0.0), okd
    return np.where(ok, e * e, 0.0), ok


def baseline(y, ok, W=WIN):
    T = y.size
    m = T // W
    if m < 1:
        return float(np.mean(y[ok])) if ok.any() else np.nan
    n = ok[: m * W].reshape(m, W).sum(1)
    s = y[: m * W].reshape(m, W).sum(1)
    g = n >= W // 2
    if not g.any():
        return float(np.mean(y[ok])) if ok.any() else np.nan
    return float(np.median(s[g] / n[g]))


def segments(y, ok, base, beta, local=None):
    """PELT on the clipped signal: list of (s, e, score, n_obs) cells [s, e); score against the local baseline (median of the
    64-cell window means within `local` cells on each side, segment excluded; 0 = the channel baseline)
    """
    LOCAL = LOCAL0 if local is None else int(local)
    T = y.size
    if not np.isfinite(base) or base <= 0 or ok.sum() < 4 * BLK:
        return []
    yc = np.minimum(y, CLIP * base)
    m = -(-T // BLK)
    pad = m * BLK - T
    yy = np.r_[np.where(ok, yc, 0.0), np.zeros(pad)]
    oo = np.r_[ok, np.zeros(pad, bool)].astype(np.float64)
    S = np.r_[0.0, np.cumsum(yy.reshape(m, BLK).sum(1))]
    N = np.r_[0.0, np.cumsum(oo.reshape(m, BLK).sum(1))]
    cps = _pelt(S, N, float(beta * np.log(max(T, 2))), MINB, MAXB, float(BLK))
    if LOCAL:  # local baseline: median of the 64-cell window means within LOCAL cells
        cy = np.r_[
            0.0, np.cumsum(np.where(ok, yc, 0.0))
        ]  # on each side of the segment (segment excluded)
        co = np.r_[0.0, np.cumsum(ok.astype(np.float64))]
    out, a = [], 0
    for b in cps.tolist():
        s, e = a * BLK, min(b * BLK, T)
        n = N[b] - N[a]
        if n >= BLK and e > s:
            bl = base
            if LOCAL:
                st = np.r_[
                    np.arange(max(0, s - LOCAL), max(0, s - WIN) + 1, WIN // 2),
                    np.arange(e, max(e, min(T, e + LOCAL) - WIN) + 1, WIN // 2),
                ]
                st = st[(st + WIN <= s) | (st >= e)]
                st = st[st + WIN <= T]
                if st.size:
                    nn = co[st + WIN] - co[st]
                    g = nn >= WIN // 2
                    if g.sum() >= 4:
                        bl = float(np.median((cy[st + WIN] - cy[st])[g] / nn[g]))
                bl = max(bl, 1e-3 * base)
            out.append((s, e, float((S[b] - S[a]) / n / bl - 1.0), int(n)))
        a = b
    return out


def _cover(segs, thr, T):
    m = np.zeros(T, bool)
    for s, e, sc, _n in segs:
        if sc >= thr:
            m[s:e] = True
    return m


def _accepted(ctx, cfg, jz):
    T, C = ctx.T, ctx.C
    p = cfg.get("acc_seg")
    if p:
        from .selfcheck_common import accepted_from_segments

        fs = sorted(glob.glob(os.path.join(p, "segments_*.json"))) if os.path.isdir(p) else [p]
        acc = np.zeros((T, C), bool)
        for f in fs:
            if not os.path.basename(f).startswith("segments_v2"):
                acc |= accepted_from_segments(f, T, C)
        return acc, "fwide_segments"
    acc = np.zeros((T, C), bool)
    if jz is not None:
        for k in ("lfdr_J2", "lfdr_J7"):
            if k in jz.files and jz[k].shape == (T, C):
                acc |= np.nan_to_num(np.asarray(jz[k], float), nan=1.0) < 0.5
    return acc, "judges_proxy"


def _judges(cfg, art):
    p = cfg.get("judges")
    if p and not os.path.exists(p):
        p = None
    if not p and art and os.path.exists(os.path.join(art, "v6_judges.npz")):
        p = os.path.join(art, "v6_judges.npz")
    if not p and art:
        from .pullback import judges_path

        p = judges_path(None, art)
    try:
        return np.load(p) if p and os.path.exists(p) else None
    except Exception:
        return None


def detect(ctx, xw, e, M1, cfg, art, alpha=0.05):
    """per-channel self-checked detection -> (list of (c, s, e, score, variant)), info"""
    from .selfcheck_common import trusted_mask, plan, batches, apply

    T, C = xw.shape
    obs = np.asarray(ctx.obs, bool) & np.isfinite(xw) & ~np.asarray(M1, bool)
    okc = obs & np.isfinite(e)
    jz = _judges(cfg, art)
    acc, acc_src = _accepted(ctx, cfg, jz)
    l3 = (
        np.asarray(jz["lfdr_J3"], float)
        if (jz is not None and "lfdr_J3" in jz.files and jz["lfdr_J3"].shape == (T, C))
        else None
    )
    pi = np.asarray(ctx.pi if getattr(ctx, "pi", None) is not None else np.ones((T, C)), float)
    tr = trusted_mask(np.where(okc, xw, np.nan), pi, acc, l3, M1)
    F = plan(np.where(okc, xw, np.nan), tr, "noise", cfg.get("rel") or str(ctx.run_id))
    B = batches(F)
    beta, mult = float(cfg["beta"]), float(cfg["thr_mult"])
    mode = cfg.get("thr", "zero")
    sform = cfg.get("stat") or ("z" if mode == "enull" else ("log" if mode == "lfdr" else "raw"))
    _stat = (
        (lambda sg: np.array([np.log1p(max(sc, -0.999)) * np.sqrt(n / 2.0) for s_, e_, sc, n in sg]))
        if sform == "z"
        else (
            (lambda sg: np.array([np.log1p(max(sc, -0.999)) for s_, e_, sc, n in sg]))
            if sform == "log"
            else (lambda sg: np.array([sc for s_, e_, sc, n in sg]))
        )
    )
    null_info = {}
    ch, found = {}, []
    for c in range(C):
        best, alt = None, {}
        for v in cfg["variants"]:
            y, ok = ysig(np.where(okc[:, c], e[:, c], 0.0), okc[:, c], v)
            base = baseline(y, ok)
            sg = segments(y, ok, base, beta, cfg["local"])
            st0 = _stat(sg)
            if mode == "enull":  # empirical null of the segment statistic (lower half, folded)
                lo_ = st0[st0 <= np.median(st0)] if st0.size else st0
                m0 = float(np.median(st0)) if st0.size else 0.0
                s0 = float(np.sqrt(np.mean((lo_ - m0) ** 2))) if lo_.size >= 4 else np.inf
                tau = m0 + float(cfg["k"]) * s0 if np.isfinite(s0) and s0 > 0 else np.inf
                fmax = np.nan
            elif mode == "lfdr":
                from .selfcheck_common import (
                    central_null,
                    lfdr_threshold,
                )  # segment statistic on ALL the channel's data,

                nl = central_null(st0)  # threshold = local-FDR threshold at the cell's FMR alpha
                tau, fmax = (lfdr_threshold(st0, nl, alpha) if st0.size >= 10 else np.inf), np.nan
                null_info[(c, v)] = dict(
                    mu0=nl.get("mu0"), sigma0=nl.get("sigma0"), pi0=nl.get("pi0"), n=nl.get("n")
                )
            elif mode == "abs":  # fixed threshold on the score (D4 levels; no recall gate)
                tau, fmax = float(cfg["tau"]), np.nan
            else:
                fa = [x for (s_, e_, sc, n), x in zip(sg, st0) if tr[s_:e_, c].mean() >= 0.5]
                fmax = max(fa) if fa else -np.inf
                tau = (
                    float(TAU[np.searchsorted(TAU, fmax, side="right")])
                    if np.isfinite(fmax)
                    else float(TAU[0])
                )
                tau = tau * mult
            hit, tot = 0, 0
            for bt in B:
                fb = [f for f in bt if f.c == c]
                if not fb or not np.isfinite(tau):
                    tot += len(fb)
                    continue
                xf, where = apply(np.where(okc, xw, np.nan), fb, cfg.get("rel") or str(ctx.run_id))
                ef = np.where(okc[:, c], e[:, c] + (xf[:, c] - xw[:, c]), 0.0)
                yf, okf = ysig(np.nan_to_num(ef), okc[:, c], v)
                sgf = segments(yf, okf, base, beta, cfg["local"])
                cov = _cover([(a_, b_, x, n) for (a_, b_, sc, n), x in zip(sgf, _stat(sgf))], tau, T)
                for f in fb:
                    tot += 1
                    hit += int(cov[f.s : f.e].mean() >= 0.5)
            rec = hit / tot if tot else 0.0
            r = dict(
                var=v,
                tau=tau,
                fa_max=(float(fmax) if np.isfinite(fmax) else None),
                recall=rec,
                n_faults=tot,
                null=null_info.get((c, v)),
                base=base,
                n_seg=len(sg),
                trusted=float(tr[:, c].mean()),
                stat=st0,
            )
            alt[v] = dict(tau=tau, fa_max=r["fa_max"], recall=rec)
            if best is None or rec > best[0]["recall"] + 1e-9:
                best = (r, sg)
        r, sg = best
        r["alt"] = alt
        r["on"] = bool((r["recall"] >= 0.3 or mode == "abs") and np.isfinite(r["tau"]))
        ch[c] = r
        stv = r.pop("stat")
        if r["on"]:
            for (s, e_, sc, n), x in zip(sg, stv):
                if x >= r["tau"]:
                    found.append((c, s, e_, sc, r["var"]))
    info = dict(
        acc_src=acc_src,
        n_faults=len(F),
        n_batches=len(B),
        trusted_frac=float(tr.mean()),
        channels={str(c): ch[c] for c in ch},
        n_on=int(sum(r["on"] for r in ch.values())),
        n_found=len(found),
        cells_found=int(sum(e_ - s for c, s, e_, sc, v in found)),
    )
    return found, info


def win_stat(y, ok, W, K, robust=False):
    """(m,) statistic of the non-overlapping W-cell windows: ln(window mean of y / local baseline), local baseline = median
    of the window means within K windows on each side (scipy median_filter, window itself included); NaN when < W/2 cells
    """
    from scipy.ndimage import median_filter

    T = y.size
    m = T // W
    if m < 8:
        return np.full(max(m, 0), np.nan)
    s_ = y[: m * W].reshape(m, W).sum(1)
    n_ = ok[: m * W].reshape(m, W).sum(1)
    g = n_ >= W // 2
    if g.sum() < 8:
        return np.full(m, np.nan)
    if robust:  # window median of y (cells not ok -> NaN)
        wm = np.where(
            g, np.nanmedian(np.where(ok[: m * W], y[: m * W], np.nan).reshape(m, W), 1), np.nan
        )
    else:
        wm = np.where(g, s_ / np.maximum(n_, 1), np.nan)
    fill = float(np.nanmedian(wm))
    loc = (
        median_filter(np.where(g, wm, fill), size=2 * K + 1, mode="nearest") if K else np.full(m, fill)
    )  # K 0: channel
    fl = max(1e-3 * fill, 1e-300)
    return np.where(g, np.log(np.maximum(wm, fl) / np.maximum(loc, fl)), np.nan)


def detect_win(ctx, xw, e, M1, cfg, art, alpha):

    from .selfcheck_common import trusted_mask, plan, batches, apply, central_null, lfdr_threshold

    T, C = xw.shape
    robs = (
        [False, True] if cfg.get("robust") == "auto" else [bool(cfg.get("robust", False))]
    )  # 'auto': both, by recall
    W = int(cfg.get("win", 32))
    K = max(1, int(cfg["local"]) // W) if int(cfg.get("local", 1024)) > 0 else 0
    obs = np.asarray(ctx.obs, bool) & np.isfinite(xw) & ~np.asarray(M1, bool)
    okc = obs & np.isfinite(e)
    jz = _judges(cfg, art)
    acc, acc_src = _accepted(ctx, cfg, jz)
    acc_src = acc_src + ("" if jz is not None else "(judges NOT found: empty)")
    l3 = (
        np.asarray(jz["lfdr_J3"], float)
        if (jz is not None and "lfdr_J3" in jz.files and jz["lfdr_J3"].shape == (T, C))
        else None
    )
    pi = np.asarray(ctx.pi if getattr(ctx, "pi", None) is not None else np.ones((T, C)), float)
    rel = cfg.get("rel") or str(ctx.run_id)
    tr = trusted_mask(np.where(okc, xw, np.nan), pi, acc, l3, M1)
    F = plan(np.where(okc, xw, np.nan), tr, "noise", rel)
    B = batches(F)
    m = T // W
    ch, found = {}, []
    for c in range(C):
        best = None
        for v, rob in [(v_, r_) for v_ in cfg["variants"] for r_ in robs]:
            src = xw if v == "dx" else e  # 'dx': first differences of x itself (no manifold)
            y, ok = ysig(np.where(okc[:, c], src[:, c], 0.0), okc[:, c], "de" if v == "dx" else v)
            st = win_stat(y, ok, W, K, rob)
            ff = np.isfinite(st)
            nl = (
                central_null(st[ff])
                if ff.sum() >= 10
                else dict(mu0=np.nan, sigma0=np.nan, pi0=1.0, n=int(ff.sum()))
            )
            tau = (
                lfdr_threshold(st[ff], nl, alpha)
                if ff.sum() >= 10 and np.isfinite(nl.get("sigma0", np.nan))
                else np.inf
            )
            hit = tot = 0
            amax = max([abs(f.amp) for f in F if f.c == c] or [0.0])
            s2 = []  # scores of the seeded 2 sigma_d faults (PATCH 2 self-verifiability)
            for bt in B:
                fb = [f for f in bt if f.c == c]
                if not fb:
                    continue
                xf, where = apply(np.where(okc, xw, np.nan), fb, rel)
                ef = np.where(okc[:, c], src[:, c] + (xf[:, c] - xw[:, c]), 0.0)
                yf, okf = ysig(np.nan_to_num(ef), okc[:, c], "de" if v == "dx" else v)
                sf = np.nan_to_num(win_stat(yf, okf, W, K, rob), nan=-np.inf)
                cov = np.zeros(T, bool)
                if np.isfinite(tau):
                    cov[: m * W] = np.repeat(sf >= tau, W)
                for f in fb:
                    tot += 1
                    hit += int(cov[f.s : f.e].mean() >= 0.5)
                    if abs(f.amp) >= 0.99 * amax:
                        i0, i1 = f.s // W, min(m, -(-f.e // W))
                        if i1 > i0:
                            s2.append(float(np.max(sf[i0:i1])))
            rec = hit / tot if tot else 0.0
            from .selfcheck_common import self_verifiable

            sv = (
                bool(self_verifiable(np.array(s2), st[ff], q=float(cfg.get("sv_q", 0.95))))
                if (cfg.get("sv") is True or (cfg.get("sv") == "robust" and rob))
                else True
            )
            r = dict(
                var=v,
                robust=rob,
                tau=float(tau),
                recall=rec,
                n_faults=tot,
                n_win=int(ff.sum()),
                sv=sv,
                n_sv=len(s2),
                null=dict(mu0=nl.get("mu0"), sigma0=nl.get("sigma0"), pi0=nl.get("pi0")),
                n_flag=int(np.sum(np.nan_to_num(st, nan=-np.inf) >= tau)),
                trusted=float(tr[:, c].mean()),
            )
            if best is None or (sv, rec) > (best[0]["sv"], best[0]["recall"] + 1e-9):
                best = (r, st)
        r, st = best
        r["on"] = bool(r["recall"] >= 0.3 and np.isfinite(r["tau"]) and r["sv"])
        ch[c] = r
        if r["on"]:
            fl = np.nan_to_num(st, nan=-np.inf) >= r["tau"]
            i = 0
            while i < m:
                if fl[i]:
                    j = i
                    while j + 1 < m and fl[j + 1]:
                        j += 1
                    found.append((c, i * W, (j + 1) * W, float(np.max(st[i : j + 1])), r["var"]))
                    i = j + 1
                else:
                    i += 1
    info = dict(
        cand="win",
        W=W,
        alpha=alpha,
        acc_src=acc_src,
        n_faults=len(F),
        n_batches=len(B),
        trusted_frac=float(tr.mean()),
        channels={str(c): ch[c] for c in ch},
        n_on=int(sum(r["on"] for r in ch.values())),
        n_found=len(found),
        cells_found=int(sum(e_ - s for c, s, e_, sc, v in found)),
    )
    return found, info


def oracle_found(path, C, var="e"):
    z = np.load(path)
    seg = np.asarray(z["seg"], np.int64).reshape(-1, 4)
    return [(int(c), int(s), int(e), 1e9, var) for c, s, e, t in seg.tolist() if t == 5 and c < C]


STATE = {}  # per Part C call: residual variants per channel (for est 'resid'); set by pre_fill


def pre_fill(p, ctx, xw, g_blk, M, segs, lfdr, p_, acc, q1, art, alpha=0.05, g_loc=None):
    """engine hook before the completion forward: in q1 calls, append the detected noise segments (accepted, p = 1)"""
    from .segment import Seg2

    cfg = cfg_of(p)
    STATE.clear()
    e = None
    if cfg.get("resid") == "mp":  # M-P in-sample projection residual on the periodic channels
        try:
            from . import s2_manifold as SM

            X = np.asarray(xw, np.float64)
            vis = np.asarray(ctx.obs, bool) & np.isfinite(X) & ~np.asarray(M, bool)
            med, sd = SM.standardize(X, vis)
            Z = (X - med) / sd
            e = np.where(vis, X - np.asarray(g_blk, np.float64), np.nan)
            mp_info = {}
            for c in range(X.shape[1]):
                P, st = _period(SM, Z[:, c], vis[:, c])
                mp_info[c] = (int(P), round(float(st), 3))
                if P <= 0 or st < SM.ACF_MIN:
                    continue
                pm = SM.PerModel(Z[:, c], vis[:, c], P)
                pr = pm.predict(Z[:, c], vis[:, c], min(int(cfg.get("mp_k", 3)), pm.kmax))
                u = vis[:, c] & np.isfinite(pr)
                e[u, c] = X[u, c] - (pr[u] * sd[c] + med[c])
            STATE["mp_resid"] = mp_info
        except Exception as ex:
            e = None
            STATE["mp_err"] = repr(ex)[:200]
    elif cfg.get("resid", "det") == "det":
        pth = cfg.get("det_path") or (os.path.join(art, "mc_det.npz") if art else None)
        try:
            d = np.load(pth)
            r = np.asarray(d["res"], np.float64)
            assert r.shape == xw.shape
            e = np.where(
                np.asarray(ctx.obs, bool) & np.isfinite(r),
                r / np.asarray(ctx.q, np.float64)[None, :],
                np.nan,
            )
            STATE["det_manifold"] = np.asarray(d["manifold"]).astype(int).tolist()
        except Exception:
            e = None
    elif cfg.get("resid"):
        try:
            e = np.asarray(np.load(cfg["resid"]), np.float64)
            assert e.shape == xw.shape
        except Exception:
            e = None
    info = dict(
        resid_src=(
            (cfg.get("resid", "det") if cfg.get("resid", "det") in ("mp", "det") else "file")
            if e is not None
            else "x-g_blk"
        ),
        det_manifold=STATE.get("det_manifold"),
        mp_resid={str(k): v for k, v in STATE.get("mp_resid", {}).items()},
        mp_err=STATE.get("mp_err"),
    )
    if e is None:
        e = np.where(np.asarray(ctx.obs, bool), xw - np.asarray(g_blk, np.float64), np.nan)
    STATE.update(e=e, var={}, base={}, cfg=cfg)  # (mp_resid / mp_err kept in info)
    found = []
    if cfg.get("oracle"):
        found = oracle_found(cfg["oracle"], ctx.C, cfg.get("ovar", "e"))
        info["oracle"] = len(found)
    elif q1 and cfg.get("detect", True):
        al = float(cfg["alpha"]) if cfg.get("alpha") is not None else float(alpha)
        if cfg.get("cand") == "ms":
            from .noise_ecg import detect_ms

            found, dinfo = detect_ms(ctx, xw, e, M, cfg, art, al, g_loc=g_loc)
        else:
            found, dinfo = (detect_win if cfg.get("cand", "win") == "win" else detect)(
                ctx, xw, e, M, cfg, art, al
            )
        info.update(dinfo)
    if cfg.get("sub"):
        from .noise_ecg import SIGMA_C

        if not (cfg.get("cand") == "ms" and q1 and cfg.get("detect", True) and not cfg.get("oracle")):
            from .selfcheck_common import scales as _sc

            okm = np.asarray(ctx.obs, bool) & np.isfinite(xw) & ~np.asarray(M, bool)
            SIGMA_C.clear()
            SIGMA_C.update({c: float(v) for c, v in enumerate(_sc(np.where(okm, xw, np.nan), okm)[0])})
    if not found:
        info["n_added"] = 0
        return segs, lfdr, p_, acc, info
    for c, s, e_, sc, v in found:
        STATE["var"][c] = v
    new = [
        Seg2(int(c), int(s), int(e_), "noise", dict(s5=dict(score=float(sc), var=v)), float(sc))
        for c, s, e_, sc, v in found
    ]
    if q1 and cfg.get(
        "sep", True
    ):  # separate forward: the v5 completion (missing cells) is untouched; the
        STATE["deferred"] = new  # segments are appended before finish2 with their own target (setup_wb)
    elif q1 or cfg.get("oracle"):
        if cfg.get("oracle") and not q1:  # diagnostic: the truth replaces the accepted set
            segs, lfdr, p_, acc = [], np.ones(0), np.zeros(0), np.zeros(0, bool)
        segs = list(segs) + new
        lfdr = np.concatenate([np.asarray(lfdr, float), np.zeros(len(new))])
        p_ = np.concatenate([np.asarray(p_, float), np.ones(len(new))])
        acc = np.concatenate([np.asarray(acc, bool), np.ones(len(new), bool)])
    info["n_added"] = len(new)
    return segs, lfdr, p_, acc, info


def _period(SM, z, vis, n_max=30000, hp=101):
    """main period for M-P: S2's acf_period on the high-passed (minus a centred hp-cell moving mean) visible stretch of at
    most n_max cells with the most visible cells (long records with baseline wander: the full-record ACF stays positive)
    """
    T = z.shape[0]
    L = min(T, n_max)
    cs = np.r_[0, np.cumsum(vis.astype(np.int64))]
    st = np.arange(0, T - L + 1, max(1, L // 4))
    a = int(st[np.argmax(cs[st + L] - cs[st])])
    zz = np.where(vis[a : a + L], z[a : a + L], np.nan)
    f = np.where(np.isfinite(zz), zz, np.nanmedian(zz) if np.isfinite(zz).any() else 0.0)
    k = np.ones(hp) / hp
    zz = zz - np.convolve(f, k, "same")
    return SM.acf_period(zz, vis[a : a + L] & np.isfinite(zz))


def _target(cfg, g_fill, hid, info, ctx=None, noise_ch=None):
    t = cfg.get("target", "fill")
    g = np.asarray(g_fill, np.float64)
    if t == "ens":
        try:
            from . import pullback_ens as _pe

            g2 = _pe.selected()
            if g2 is not None:
                info["target_src"] = "pullback_ens"
                return np.where(hid, np.asarray(g2, np.float64), g)
        except Exception as ex:  # module absent in this tree
            info["target_err"] = repr(ex)[:200]
    if (
        t == "mp" and ctx is not None
    ):  # M-P periodic manifold (S2's s2_manifold.PerModel, read-only copy)
        try:
            from . import s2_manifold as SM

            X = np.asarray(ctx.X, np.float64)
            obs = np.asarray(ctx.obs, bool) & np.isfinite(X)
            vis = obs & ~hid
            med, sd = SM.standardize(X, vis, obs)
            Z = (X - med) / sd
            g = g.copy()
            per = {}
            for c in np.flatnonzero(hid.any(0) & noise_ch):
                P, st = _period(SM, Z[:, c], vis[:, c])
                per[int(c)] = (int(P), round(float(st), 3))
                if P <= 0 or st < SM.ACF_MIN:
                    continue
                pm = SM.PerModel(Z[:, c], vis[:, c], P)
                pr = pm.predict(Z[:, c], vis[:, c], min(int(cfg.get("mp_k", 3)), pm.kmax))
                u = hid[:, c] & np.isfinite(pr)
                g[u, c] = pr[u] * sd[c] + med[c]
            info["target_src"], info["mp_period"] = "mp", per
            return g
        except Exception as ex:
            info["target_err"] = repr(ex)[:300]
    info["target_src"] = "fill"
    return g


class S5WB(NoiseWB):
    def __init__(self, cfg, g, hid, info):
        super().__init__("shrink_fill", "diff", g, None, hid, info)
        self.cfg, self.cap, self.est = cfg, float(cfg["cap"]), cfg["est"]

    def ex_resid(self, seg, ctx):
        c, s, e = int(seg.c), int(seg.s), int(seg.e)
        E = STATE.get("e")
        if E is None:
            return np.nan
        v = STATE["var"].get(c, "e")
        key = (c, v)
        if v == "dx":  # first differences of x itself
            E = np.asarray(ctx.X, np.float64)
        ok = np.asarray(ctx.obs[:, c], bool) & np.isfinite(E[:, c])
        if key not in STATE["base"]:
            y, okv = ysig(np.where(ok, E[:, c], 0.0), ok, "de" if v == "dx" else v)
            STATE["base"][key] = (baseline(y, okv), y, okv)
        base, y, okv = STATE["base"][key]
        m = okv[s:e]
        if m.sum() < 4 or not np.isfinite(base):
            return np.nan
        return max(0.0, float(np.mean(np.minimum(y[s:e][m], CLIP * base))) - base)

    def correct(self, seg, ctx, r_blk, cand):
        c, s, e = int(seg.c), int(seg.s), int(seg.e)
        med, q = float(ctx.med[c]), float(ctx.q[c])
        xr = np.asarray(ctx.X_raw[s:e, c], np.float64)
        ok = np.asarray(ctx.obs[s:e, c], bool) & np.isfinite(xr)
        g = np.asarray(self.g[s:e, c], np.float64)
        gr = g * q + med
        x = np.asarray(ctx.X[s:e, c], np.float64)
        okr = ok & np.isfinite(x) & np.isfinite(g)
        sr2 = float(np.mean((x[okr] - g[okr]) ** 2)) if okr.any() else 0.0
        ex = self.ex_resid(seg, ctx) if self.est == "resid" else self.noise_var(seg, ctx, cand)
        k = float(np.clip(ex / sr2, 0.0, self.cap)) if (sr2 > 0 and np.isfinite(ex)) else 0.0
        if k < float(self.cfg.get("kmin", 0.0)):  # estimated noise share too small: keep the observation
            k = 0.0
        if self.cfg.get("sub") and k > 0:
            from .noise_ecg import SIGMA_C

            sc = SIGMA_C.get(c)
            mc = float(np.mean(np.abs(k * (x[okr] - g[okr])))) if okr.any() else 0.0
            if sc is not None and np.isfinite(sc) and mc < float(self.cfg["sub"]) * sc:
                k = 0.0
                self.st["sub_drop"] = self.st.get("sub_drop", 0) + 1
        out = xr - k * (xr - gr)
        out = np.where(np.isfinite(out), out, xr)
        out[~ok] = np.nan
        st = self.st
        st["n"] += 1
        st["cells"] += int(ok.sum())
        st["k_sum"] += k
        st["k_gt_half"] += int(k > 0.5)
        st["src"][self.est] = st["src"].get(self.est, 0) + 1
        return out


def setup_wb(p, ctx, segs, p_, acc, lo, hid, g_fill, info, g_fill_val=None):
    """engine hook before finish2 (after noise_wb): deferred q1 segments (sep) are appended (accepted, p = 1) with the target
    of a separate completion forward (v5 hidden set u the noise segments hidden; the missing cells keep v5's g_fill);
    writeback.NOISE_WB = S5WB when the write-back is on and >= 1 accepted noise segment is written.
    Returns (segs, p, acc, info)."""
    from . import writeback as _wb

    cfg = cfg_of(p)
    dfr = STATE.pop("deferred", None)
    if dfr:
        if g_fill is None or hid is None or g_fill_val is None:
            info["deferred_dropped"] = len(dfr)
        else:
            Hn = np.zeros(np.asarray(hid).shape, bool)
            for sg in dfr:
                Hn[sg.s : sg.e, sg.c] = True
            g_fill = np.where(Hn, np.asarray(g_fill_val(Hn), np.float64), np.asarray(g_fill, np.float64))
            hid = np.asarray(hid, bool) | Hn
            segs = list(segs) + list(dfr)
            p_ = np.concatenate([np.asarray(p_, float), np.ones(len(dfr))])
            acc = np.concatenate([np.asarray(acc, bool), np.ones(len(dfr), bool)])
            info["deferred"] = len(dfr)
    if not cfg.get("wb", True):
        return segs, p_, acc, info
    n = sum(1 for sg, a, pj in zip(segs, acc, p_) if a and pj >= lo and sg.type == "noise")
    info["wb_noise_segments"] = int(n)
    if n == 0 or g_fill is None or hid is None:
        return segs, p_, acc, info
    nch = np.zeros(ctx.C, bool)
    for sg, a, pj in zip(segs, acc, p_):
        if a and pj >= lo and sg.type == "noise":
            nch[int(sg.c)] = True
    g = _target(cfg, g_fill, np.asarray(hid, bool), info, ctx, nch)
    _wb.NOISE_WB = S5WB(cfg, g, np.asarray(hid, bool), info)
    return segs, p_, acc, info


def save_info(art, tag, info):
    if art:
        try:
            json.dump(info, open(os.path.join(art, f"s5_noise_{tag}.json"), "w"), default=float)
        except Exception:
            pass
