import os
import numpy as np

DEF = dict(
    Lb=512,
    bs=8,
    pen=1.0,
    minL=64,
    maxmerge=4,
    bref=False,
    sign_min=0.8,
    r2_min=0.5,
    alpha=0.05,
    resid="ml",
    fit="fill",
    score="J",
    confirm=0.5,
    amin=2.0,
    fallback="keep",
    sv=None,
    calib="lfdr",
    rec_min=0.3,
    p_min=0.7,
    overlap=0.5,
    refine=True,
    theta_floor=0.0,
    theta_mult=1.0,
    level=False,
    seeded=True,
)


# --------------------------------------------------------------------------------------------------- residuals
def checker_pred(X, base_hidden, fill, Lb=512):
    T, C = X.shape
    best = np.full((T, C), np.nan)
    depth = np.full((T, C), -1.0)
    t = np.arange(T)
    for off in (0, Lb // 2):
        k = (t + off) // Lb
        pos = (t + off) % Lb
        dep = np.minimum(pos, Lb - 1 - pos).astype(float)
        for p in (0, 1):
            hid = (k[:, None] + np.arange(C)[None]) % 2 == p
            g = fill(X, hid | base_hidden)
            upd = hid & (dep[:, None] > depth)
            best[upd] = g[upd]
            depth[upd] = np.broadcast_to(dep[:, None], (T, C))[upd]
    return best


# --------------------------------------------------------------------------------------------------- PELT
def pelt_linear(y, beta, minseg=4):
    n = len(y)
    k = np.arange(n, dtype=float)
    P = lambda a: np.r_[0.0, np.cumsum(a)]
    S1, Sk, Skk, Sy, Sky, Syy = P(np.ones(n)), P(k), P(k * k), P(y), P(k * y), P(y * y)

    def cost(i, j):
        m = S1[j] - S1[i]
        a = Sk[j] - Sk[i]
        aa = Skk[j] - Skk[i]
        b = Sy[j] - Sy[i]
        ab = Sky[j] - Sky[i]
        bb = Syy[j] - Syy[i]
        det = m * aa - a * a
        if det <= 1e-12:
            return bb - b * b / max(m, 1)
        return bb - (aa * b * b - 2 * a * b * ab + m * ab * ab) / det

    F = np.full(n + 1, np.inf)
    F[0] = -beta
    last = np.zeros(n + 1, int)
    R = [0]
    for t in range(minseg, n + 1):
        cand = [s for s in R if t - s >= minseg]
        vals = np.array([F[s] + cost(s, t) for s in cand]) + beta
        i = int(np.argmin(vals))
        F[t] = vals[i]
        last[t] = cand[i]
        R = [s for s, v in zip(cand, vals) if v - beta <= F[t]] + [s for s in R if t - s < minseg] + [t]
    bk = [n]
    t = n
    while t > 0:
        t = int(last[t])
        bk.append(t)
    return sorted(set(bk))


def candidates(r, ok, cfg):
    bs = cfg["bs"]
    T = len(r)
    nb = T // bs
    rr = np.where(ok, r, 0.0)[: nb * bs].reshape(nb, bs)
    cnt = ok[: nb * bs].reshape(nb, bs).sum(1)
    idx = np.flatnonzero(cnt > 0)
    if idx.size < 8:
        return []
    y = rr.sum(1)[idx] / cnt[idx]
    d = np.diff(y)
    sb = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2) + 1e-9
    bk = pelt_linear(y / sb, cfg["pen"] * np.log(len(y)))
    cells = [int(idx[b]) * bs if b < len(idx) else T for b in bk]
    if cfg.get("bref"):  # breakpoints refined to the cell with the largest local step (+-bs)
        cs = np.r_[0.0, np.cumsum(np.where(ok, r, 0.0))]
        cn = np.r_[0, np.cumsum(ok)]
        k = 4

        def step(p):
            if p - k < 0 or p + k > T:
                return -1.0
            n1, n2 = cn[p] - cn[p - k], cn[p + k] - cn[p]
            return abs((cs[p] - cs[p - k]) / n1 - (cs[p + k] - cs[p]) / n2) if n1 and n2 else -1.0

        ref = []
        for p in cells:
            if 0 < p < T:
                cand_p = range(max(1, p - bs), min(T - 1, p + bs) + 1)
                p = max(cand_p, key=step)
            ref.append(int(p))
        cells = sorted(set(ref))
    out = set()
    for i in range(len(cells) - 1):
        for j in range(i + 1, min(len(cells), i + 1 + cfg["maxmerge"])):
            if cells[j] - cells[i] >= cfg["minL"]:
                out.add((cells[i], cells[j]))
    return sorted(out)


# --------------------------------------------------------------------------------------------------- ramp fits
def _base(r, ok, s, e, flank=64, end=False):
    L = e - s
    a, b = (e, min(len(r), e + min(flank, L))) if end else (max(0, s - min(flank, L)), s)
    w = np.flatnonzero(ok[a:b]) + a
    if w.size < 8:
        a, b = (max(0, s - min(flank, L)), s) if end else (e, min(len(r), e + min(flank, L)))
        w = np.flatnonzero(ok[a:b]) + a
    return float(np.median(r[w])) if w.size >= 8 else 0.0


def ramp_fit(r, ok, s, e, end=False, base=None):
    """start-anchored (end=False) or end-anchored ramp through the flank baseline -> (b, r2, agree, n)"""
    L = e - s
    w = ok[s:e]
    if w.sum() < max(16, L // 2):
        return 0.0, -1.0, 0.0, int(w.sum())
    base = _base(r, ok, s, e, end=end) if base is None else base
    t = (np.arange(L, 0, -1) if end else np.arange(1, L + 1)).astype(float)
    y = r[s:e] - base
    tw, yw = t[w], y[w]
    b = float(yw @ tw / (tw @ tw))
    sse = float(np.sum((yw - b * tw) ** 2))
    sst = float(np.sum((yw - yw.mean()) ** 2)) + 1e-12
    k = max(5, L // 8)
    ys = np.convolve(np.where(w, y, 0.0), np.ones(k), "same") / np.maximum(
        np.convolve(w.astype(float), np.ones(k), "same"), 1
    )
    agree = float(np.mean(np.sign(ys[w]) == np.sign(b)))
    return b, 1 - sse / sst, agree, int(w.sum())


def _glr(r, ok, s, e, end=False):
    """|sum y t| / sqrt(sum t^2) of the start- (end-) anchored ramp through the flank baseline (z before scaling)"""
    L = e - s
    w = ok[s:e]
    if w.sum() < max(16, L // 2):
        return 0.0
    t = (np.arange(L, 0, -1) if end else np.arange(1, L + 1)).astype(float)[w]
    y = r[s:e][w] - _base(r, ok, s, e, end=end)
    return float(abs(y @ t) / np.sqrt(t @ t))


def refine_bounds(r, ok, s, e, minL=64, step=8):
    """max GLRT (explained SS of a start-anchored ramp, baseline 0 inside a hidden window) over s' in [s, s+L/3], e' in [e-L/3, e]"""
    L = e - s
    best = (-1.0, s, e)
    y = np.where(ok, r, 0.0)
    for s2 in range(s, s + L // 3 + 1, step):
        for e2 in range(e, e - L // 3 - 1, -step):
            if e2 - s2 < minL:
                continue
            t = np.arange(1, e2 - s2 + 1, dtype=float) * ok[s2:e2]
            num = float(y[s2:e2] @ t)
            den = float(t @ t)
            if den > 0 and num * num / den > best[0]:
                best = (num * num / den, s2, e2)
    return best[1], best[2]


# --------------------------------------------------------------------------------------------------- detection
def _zscore(r, ok, s, e, sr, end=False):
    """signed GLR z of the start- (end-) anchored ramp through the flank baseline"""
    L = e - s
    w = ok[s:e]
    if w.sum() < max(16, L // 2):
        return np.nan
    t = (np.arange(L, 0, -1) if end else np.arange(1, L + 1)).astype(float)[w]
    y = r[s:e][w] - _base(r, ok, s, e, end=end)
    return float((y @ t) / np.sqrt(t @ t) / sr)


def _jump(r, ok, s, e, sd):
    """return step at the segment end: median of the last k residuals inside minus the first k after, / sd of r's differences"""
    L = e - s
    k = max(4, min(16, L // 4))
    a = r[max(s, e - k) : e][ok[max(s, e - k) : e]]
    b = r[e : e + k][ok[e : e + k]]
    if a.size < 3 or b.size < 3:
        return np.nan
    return float((np.median(a) - np.median(b)) / sd)


def _thresholds(z, alpha):
    """PATCH 1: per-channel empirical null (central matching) of the candidates' scores; local-fdr threshold at alpha,
    both tails of the signed score"""
    from .selfcheck_common import central_null, lfdr_threshold

    z = np.asarray(z, float)
    z = z[np.isfinite(z)]
    if z.size < 10:
        return np.inf, -np.inf, {}
    nl = central_null(z)
    hi = lfdr_threshold(z, nl, alpha)
    nl2 = central_null(-z)
    lo = -lfdr_threshold(-z, nl2, alpha)
    return hi, lo, dict(mu0=nl["mu0"], sigma0=nl["sigma0"], pi0=nl["pi0"], n=nl["n"])


def scan(X, ok, base_hidden, fill, sc, cfg, r=None):
    """detection residual r (given: S2 cache M-L channel-out residual, scaled units; None: VAE checker hole residual)
    -> per channel all PELT candidates with (z, z_mirror, shape) -> ({c: cands}, r)"""
    T, C = X.shape
    if r is None:
        r = X - checker_pred(X, base_hidden, fill, cfg["Lb"])
    out = {}
    for c in range(C):
        okc = ok[:, c] & np.isfinite(r[:, c])
        rc = np.where(okc, r[:, c], 0.0)
        v = rc[okc]
        sr = 1.4826 * np.median(np.abs(v - np.median(v))) + 1e-9 if v.size else 1.0
        dd = np.diff(rc)[okc[1:] & okc[:-1]]
        sd = 1.4826 * np.median(np.abs(dd - np.median(dd))) + 1e-9 if dd.size else 1.0
        sc_c = sc[c] if sc[c] > 0 else 1.0
        L = []
        for s, e in candidates(rc, okc, cfg):
            z = _zscore(rc, okc, s, e, sr)
            zm = _zscore(rc, okc, s, e, sr, end=True)
            J = _jump(rc, okc, s, e, sd)
            J = J * np.sign(z) if np.isfinite(z) else np.nan  # signed with the ramp
            b, r2, ag, n = ramp_fit(rc, okc, s, e)
            bm, r2m, agm, _ = ramp_fit(rc, okc, s, e, end=True)
            L.append(
                dict(
                    s=int(s),
                    e=int(e),
                    z=z,
                    zm=zm,
                    J=J,
                    b=b,
                    A=abs(b) * (e - s) / sc_c,
                    pass_f=bool(r2 >= cfg["r2_min"] and ag >= cfg["sign_min"]),
                    pass_m=bool(r2m >= cfg["r2_min"] and agm >= cfg["sign_min"]),
                )
            )
        out[c] = L
    return out, r


def calibrate(res, tr, cfg):
    """per channel (hi, lo) thresholds of the signed score. 'lfdr' (PATCH 1, deployed): central-matching null of every
    candidate's score, local-fdr threshold at the cell's FMR alpha. 'mirror' (comparison): the end-anchored score of the
    same candidates (time-reversed series) as the null sample, threshold = its largest |z| on shape-passing windows.
    """
    th = {}
    for c, L in res.items():
        if cfg["calib"] == "mirror":
            m = (
                max([abs(z["zm"]) for z in L if z["pass_m"] and np.isfinite(z["zm"])], default=0.0)
                * cfg["theta_mult"]
            )
            th[c] = (m + 1e-9, -m - 1e-9, {})
        else:
            hi, lo, nl = _thresholds([z["z"] for z in L], cfg["alpha"])
            jhi, _, jnl = _thresholds(
                [z["J"] for z in L], cfg["alpha"]
            )  # end-step score (signed with the ramp): upper tail
            th[c] = (
                hi * cfg["theta_mult"] if np.isfinite(hi) else hi,
                lo * cfg["theta_mult"] if np.isfinite(lo) else lo,
                nl,
                jhi,
            )
    return th


def _trig(z, t, score):
    zt = np.isfinite(z["z"]) and (z["z"] >= t[0] or z["z"] <= t[1])
    jt = len(t) > 3 and np.isfinite(z["J"]) and z["J"] >= t[3]
    return {"z": zt, "J": jt, "and": zt and jt, "or": zt or jt}[score]


def select(res, th, cfg):
    """triggered windows: score beyond the channel threshold + start-anchored shape test; greedy non-overlapping by |z|"""
    out = {}
    for c, L in res.items():
        cand = [
            z
            for z in L
            if z["pass_f"] and _trig(z, th[c], cfg["score"] if cfg["calib"] == "lfdr" else "z")
        ]
        cand.sort(key=lambda z: -abs(z["z"]))
        sel = []
        used = []
        for z in cand:
            if all(z["e"] <= a or z["s"] >= b for a, b in used):
                sel.append(z)
                used.append((z["s"], z["e"]))
        out[c] = sel
    return out


def selfcheck(X, X_raw, ok, base_hidden, fill, sc, q, tr, rel, th, cfg, r=None):
    """seeded ramp recall per channel at the thresholds (seeder of selfcheck_common, ramp faults in the trusted region).
    With a channel-out residual r (M-L: x[:, c] never enters pred[:, c]) the faulted residual is exactly r + fault.
    """
    from .selfcheck_common import plan, batches, apply

    F = plan(X_raw, tr, "ramp", rel)
    hits = {c: [] for c in range(X.shape[1])}
    seed2 = {c: [] for c in range(X.shape[1])}
    for bt in batches(F):
        xf, where = apply(X_raw, bt)
        Xf = X + (xf - np.where(np.isfinite(X_raw), X_raw, 0.0)) / q[None, :]
        Xf = np.where(np.isfinite(X), Xf, np.nan)
        res, _ = scan(Xf, ok, base_hidden, fill, sc, cfg, r=(None if r is None else r + (Xf - X)))
        sel = select(res, th, cfg)
        for f in bt:
            L = f.e - f.s
            hits[f.c].append(
                any(min(z["e"], f.e) - max(z["s"], f.s) >= cfg["overlap"] * L for z in sel[f.c])
            )
            if abs(abs(f.amp) - 2.0 * sc[f.c] * q[f.c]) <= 1e-6 * max(
                1.0, abs(f.amp)
            ):  # PATCH 2: the 2 sigma_c faults
                v = [
                    z["J"]
                    for z in res[f.c]
                    if z["pass_f"]
                    and np.isfinite(z["J"])
                    and min(z["e"], f.e) - max(z["s"], f.s) >= cfg["overlap"] * L
                ]
                seed2[f.c].append(max(v) if v else -np.inf)
    selfcheck.seed2 = seed2
    return {c: (float(np.mean(v)) if v else 0.0) for c, v in hits.items()}, len(F)


def detect(X, X_raw, ok, base_hidden, fill, sc, q, tr, rel, cfg=None, r=None):
    """-> dict(segs [(c, s, e)], theta, recall, on, g_h, r)"""
    cfg = dict(DEF, **(cfg or {}))
    res, r = scan(X, ok, base_hidden, fill, sc, cfg, r=r)
    th = calibrate(res, tr, cfg)
    if cfg["seeded"]:
        rec, nF = selfcheck(
            X,
            X_raw,
            ok,
            base_hidden,
            fill,
            sc,
            q,
            tr,
            rel,
            th,
            cfg,
            r=(r if cfg["resid"] == "ml" else None),
        )
    else:
        rec, nF = {c: 1.0 for c in res}, 0
    on = {c: rec[c] >= cfg["rec_min"] for c in res}
    sv = None
    if cfg.get("sv") and cfg["seeded"]:  # PATCH 2 self-verifiability of the channel (ramp type, score J)
        from .selfcheck_common import self_verifiable

        sv = {
            c: bool(
                self_verifiable(
                    selfcheck.seed2.get(c, []),
                    [z["J"] for z in res[c] if np.isfinite(z["J"])],
                    float(cfg["sv"]),
                )
            )
            for c in res
        }
        on = {c: on[c] and sv[c] for c in res}
    sel = select(res, th, cfg)
    segs = [(c, z["s"], z["e"]) for c in res if on[c] for z in sel[c]]
    hid = np.zeros(X.shape, bool)
    for c, s, e in segs:
        hid[s:e, c] = True
    g_h = fill(X, hid | base_hidden) if segs else None
    n_det = len(segs)
    if segs and cfg["confirm"] > 0:  # second view: the VAE hole residual (segments hidden) must show
        keep = []  # the same start-anchored ramp (same sign, >= confirm x amplitude)
        for c, s, e in segs:
            okc = ok[:, c] & np.isfinite(r[:, c])
            rc = np.where(okc, r[:, c], 0.0)
            b1 = ramp_fit(rc, okc, s, e)[0]
            rv = np.where(ok[:, c], X[:, c] - g_h[:, c], 0.0)
            b2 = ramp_fit(rv, ok[:, c], s, e, base=0.0)[0]
            if (
                np.sign(b1) == np.sign(b2)
                and abs(b2) >= cfg["confirm"] * abs(b1)
                and abs(b2) * (e - s) >= cfg["amin"] * (sc[c] if sc[c] > 0 else 1.0)
            ):
                keep.append((c, s, e))
        segs = keep
        if segs:
            hid = np.zeros(X.shape, bool)
            for c, s, e in segs:
                hid[s:e, c] = True
            g_h = fill(X, hid | base_hidden)
    return dict(
        segs=segs,
        n_det=n_det,
        theta=th,
        recall=rec,
        on=on,
        sv=sv,
        n_seeded=nF,
        res=res,
        sel=sel,
        g_h=g_h,
        cfg=cfg,
        r=r,
    )


# --------------------------------------------------------------------------------------------------- repair
def repair(X_raw, med, q, segs, g_h, ok, cfg=None, r=None):
    """type-parameter correction of the detected segments (raw units); the ramp / level parameters are fitted on the
    detection residual r (fit='resid', scaled units) or on the targeted completion residual x - g_h (fit='fill');
    the fallback ('fill') writes g_h. -> (Y, changed mask, info)"""
    cfg = dict(DEF, **(cfg or {}))
    Y = np.array(X_raw, float, copy=True)
    ch = np.zeros(Y.shape, bool)
    info = []
    gr = g_h * q[None, :] + med[None, :]
    rs = (X_raw - gr) / q[None, :] if (r is None or cfg["fit"] == "fill") else np.asarray(r, float)
    for c, s, e in segs:
        if cfg["refine"]:
            okr = ok[:, c] & np.isfinite(rs[:, c])
            rr0 = np.where(okr, rs[:, c], 0.0)
            if r is not None and cfg["fit"] == "resid":
                rr0 = np.where(okr, rr0 - _base(rr0, okr, s, e), 0.0)
            s, e = refine_bounds(rr0, okr, s, e, cfg["minL"])
        A = 0.0
        L = e - s
        t = np.arange(1, L + 1, dtype=float)
        o = ok[s:e, c]
        rr = rs[s:e, c] - (
            _base(np.nan_to_num(rs[:, c]), ok[:, c] & np.isfinite(rs[:, c]), s, e)
            if (r is not None and cfg["fit"] == "resid")
            else 0.0
        )
        o = o & np.isfinite(rr)
        # type posterior: start-anchored ramp vs constant level (BIC, 1 parameter each) on the hidden residual
        rw, tw = rr[o], t[o]
        n = max(int(o.sum()), 2)
        bb = float(rw @ tw / (tw @ tw))
        sse_r = float(np.sum((rw - bb * tw) ** 2)) + 1e-12
        dl = float(np.median(rw))
        sse_l = float(np.sum((rw - dl) ** 2)) + 1e-12
        ll = -0.5 * n * np.log(np.array([sse_r, sse_l]) / n)
        post = np.exp(ll - ll.max())
        post /= post.sum()
        if post[0] >= cfg["p_min"]:
            v = X_raw[s:e, c] - q[c] * bb * t
            kind = "ramp"
        elif cfg["level"] and post[1] >= cfg["p_min"]:
            v = X_raw[s:e, c] - q[c] * dl
            kind = "level"
        elif cfg["fallback"] == "fill":
            v = gr[s:e, c]
            kind = "fill"
        else:  # 'keep': an unconfirmed type keeps the observation
            info.append(
                dict(c=int(c), s=int(s), e=int(e), kind="keep", p_ramp=float(post[0]), A=float(A))
            )
            continue
        v = np.where(o, v, Y[s:e, c])
        Y[s:e, c] = v
        ch[s:e, c] = o
        info.append(dict(c=int(c), s=int(s), e=int(e), kind=kind, p_ramp=float(post[0]), A=float(A)))
    return Y, ch, info


# --------------------------------------------------------------------------------------------------- engine hook
def run_engine(spec, ctx, Y, flags, M0, fill_fn, art, judges_path, segs, acc, rws, alpha=0.05):

    import time as _time
    from .selfcheck_common import trusted_mask, scales

    t0 = _time.time()
    cfg = dict(DEF, alpha=float(alpha))
    cfg.update(spec if isinstance(spec, dict) else {})  # FMR alpha of the cell unless overridden
    X, Xr = np.asarray(ctx.X, float), np.asarray(ctx.X_raw, float)
    T, C = X.shape
    obs = np.asarray(ctx.obs, bool)
    M0 = np.asarray(M0, bool)
    lj3 = None
    import os

    if art and os.path.exists(os.path.join(art, "v6_judges.npz")):
        judges_path = os.path.join(art, "v6_judges.npz")
    if judges_path is None:
        from .pullback import judges_path as _jp

        judges_path = _jp(None, art)
    if judges_path:
        with np.load(judges_path) as z:
            lj3 = z["lfdr_J3"] if "lfdr_J3" in z.files else None
    accm = np.zeros((T, C), bool)
    for sg, a in zip(segs, acc):
        if a:
            accm[sg.s : sg.e, sg.c] = True
    if rws is not None:
        for a_, b_ in zip(rws[0].tolist(), rws[1].tolist()):
            accm[a_:b_, :] = True
    tr = trusted_mask(Xr, ctx.pi, accm, lj3, M0)
    sc = scales(Xr, tr)[0] / np.asarray(ctx.q, float)
    ok = obs & ~M0
    bh = M0 | ~obs
    r = None
    if cfg["resid"] == "ml":  # S2 cache: M-L channel-out LOO residual (raw) -> scaled units
        parts = os.path.normpath(art).split(os.sep) if art else []
        mp = os.path.join(art, "mc_ml.npz") if art else ""
        if not (mp and os.path.exists(mp)):
            mp = (
                os.path.join(
                    cfg.get("cache", os.environ.get("CREDO_CACHE", "runs/manifold_cache")),
                    *parts[-4:],
                    "ml.npz"
                )
                if len(parts) >= 4
                else ""
            )
        if mp and os.path.exists(mp):
            with np.load(mp) as z:
                r = np.asarray(z["res"], float) / np.asarray(ctx.q, float)[None, :]
        elif (
            cfg.get("no_cache", "skip") == "skip"
        ):  # no M-L evidence -> the operator stays off (validated only on M-L)
            return (
                Y,
                flags,
                dict(
                    n_segs=0,
                    used=False,
                    why="no mc_ml.npz",
                    resid=None,
                    seconds=round(_time.time() - t0, 1),
                ),
            )
        else:
            cfg["resid"] = "checker"
    Dd = detect(X, Xr, ok, bh, fill_fn, sc, np.asarray(ctx.q, float), tr, str(ctx.run_id), cfg, r=r)
    Yr, ch, info = (
        repair(
            Xr,
            np.asarray(ctx.med, float),
            np.asarray(ctx.q, float),
            Dd["segs"],
            Dd["g_h"],
            ok,
            cfg,
            r=Dd["r"],
        )
        if Dd["segs"]
        else (Xr, np.zeros((T, C), bool), [])
    )
    ch &= obs
    Y = np.array(Y, copy=True)
    Y[ch] = Yr[ch]
    flags = np.asarray(flags, bool) | ch
    kinds = {}
    for i in info:
        kinds[i["kind"]] = kinds.get(i["kind"], 0) + 1
    summ = dict(
        n_segs=len(info),
        n_detected=int(Dd.get("n_det", len(info))),
        kinds=kinds,
        changed_frac=float(ch[obs].mean()) if obs.any() else 0.0,
        theta={
            str(c): [round(float(v[0]), 3), round(float(v[1]), 3)]
            + ([round(float(v[3]), 3)] if len(v) > 3 else [])
            for c, v in Dd["theta"].items()
        },
        recall={str(c): round(float(v), 3) for c, v in Dd["recall"].items()},
        channels_on=[int(c) for c, v in Dd["on"].items() if v],
        sv=(None if Dd.get("sv") is None else [int(c) for c, v in Dd["sv"].items() if v]),
        n_seeded=int(Dd["n_seeded"]),
        resid=cfg["resid"],
        segs=info,
        seconds=round(_time.time() - t0, 1),
        judges=bool(lj3 is not None),
        used=True,
    )
    return Y, flags, summ
