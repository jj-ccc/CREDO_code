import numpy as np

K_LQ = 4
MIN_ROW_HOLES = 40
ROW_HOLE_LEVEL = [""]
CHUNK = 8192
OVL = 512
CLIP_D = 6.0


# ------------------------------------------------------------------------------------------------ simple candidates
def lin_fill(X, H):
    X = np.asarray(X, np.float64)
    vis = ~np.asarray(H, bool) & np.isfinite(X)
    T, C = X.shape
    t = np.arange(T)
    out = np.array(X, copy=True)
    for c in range(C):
        v = vis[:, c]
        if v.sum() == 0:
            out[:, c] = 0.0
            continue
        out[:, c] = np.where(v, X[:, c], np.interp(t, t[v], X[v, c]))
    return out


def cubic_fill(X, H):
    from scipy.interpolate import CubicSpline

    X = np.asarray(X, np.float64)
    vis = ~np.asarray(H, bool) & np.isfinite(X)
    out = lin_fill(X, H)
    t = np.arange(X.shape[0])
    for c in range(X.shape[1]):
        v = vis[:, c]
        if v.sum() < 4 or v.all():
            continue
        tv = t[v]
        h = ~v & (t > tv[0]) & (t < tv[-1])
        if h.any():
            out[h, c] = CubicSpline(tv, X[v, c], bc_type="natural")(t[h])
    return out


def _runs(m):
    d = np.diff(np.r_[0, np.asarray(m, np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def locquad_fill(X, H, k=K_LQ):
    X = np.asarray(X, np.float64)
    vis = ~np.asarray(H, bool) & np.isfinite(X)
    out = lin_fill(X, H)
    T, C = X.shape
    for c in range(C):
        v = vis[:, c]
        idx = np.flatnonzero(v)
        if idx.size < 3:
            continue
        for s, e in zip(*_runs(~v)):
            if s == 0 or e == T:
                continue
            i0 = np.searchsorted(idx, s)
            nb = idx[max(i0 - k, 0) : i0 + k]
            if nb.size < 3:
                continue
            tt = nb - s
            A = np.stack([np.ones_like(tt), tt, tt * tt], 1).astype(np.float64)
            coef = np.linalg.lstsq(A, X[nb, c], rcond=None)[0]
            q = np.arange(e - s, dtype=np.float64)
            out[s:e, c] = coef[0] + coef[1] * q + coef[2] * q * q
    return out


# ------------------------------------------------------------------------------------------------ state space
def _robust_scale(v):
    v = v[np.isfinite(v)]
    if v.size < 8:
        return 1.0
    s = 1.4826 * np.median(np.abs(v - np.median(v)))
    return float(s) if s > 1e-12 else float(np.std(v) or 1.0)


def kf_params(Z, vis, trusted=None):
    """Z standardised (T, C); vis visible; trusted (T, C) or None -> (Q, R diag, A or None) from trusted increments"""
    tr = vis if trusted is None else (vis & np.asarray(trusted, bool))
    D = np.diff(Z, axis=0)
    ok = tr[1:] & tr[:-1]
    rows = ok.all(1) & (np.abs(np.where(ok, D, 0.0)) <= CLIP_D).all(1)
    Dr = D[rows]
    C = Z.shape[1]
    if Dr.shape[0] < 4 * C + 10:
        return np.eye(C), np.zeros(C), Dr
    V = np.cov(Dr.T).reshape(C, C)
    r2 = rows[1:] & rows[:-1]
    if r2.sum() > 10:
        D1, D0 = D[1:][r2], D[:-1][r2]
        g1 = np.mean((D1 - D1.mean(0)) * (D0 - D0.mean(0)), 0)
    else:
        g1 = np.zeros(C)
    R = np.clip(-g1, 0.0, 0.45 * np.diag(V))
    return V, R, Dr


def _psd(M, floor=1e-6):
    M = 0.5 * (M + M.T)
    w, U = np.linalg.eigh(M)
    return (U * np.maximum(w, floor)) @ U.T


def _kf_rts(Y, O, F, Q, Hm, R, a0, P0):
    """generic KF + RTS on one chunk. Y (n, C), O (n, C) observed, state dim k, F (k, k), Q (k, k), Hm (C, k) obs matrix,
    R (C,) diag -> smoothed observation means (n, C)"""
    n, C = Y.shape
    k = F.shape[0]
    ap = np.zeros((n, k))
    Pp = np.zeros((n, k, k), np.float64)
    af = np.zeros((n, k))
    Pf = np.zeros((n, k, k), np.float64)
    a, P = a0, P0
    FT = F.T
    for t in range(n):
        a = F @ a
        P = F @ P @ FT + Q
        ap[t] = a
        Pp[t] = P
        o = O[t]
        if o.any():
            Ho = Hm[o]
            S = Ho @ P @ Ho.T + np.diag(R[o] + 1e-9)
            PH = P @ Ho.T
            K = np.linalg.solve(S, PH.T).T
            a = a + K @ (Y[t, o] - Ho @ a)
            P = P - K @ PH.T
        af[t] = a
        Pf[t] = P
    as_ = np.zeros((n, k))
    as_[-1] = af[-1]
    for t in range(n - 2, -1, -1):
        J = np.linalg.solve(Pp[t + 1].T, (Pf[t] @ FT).T).T
        as_[t] = af[t] + J @ (as_[t + 1] - ap[t + 1])
    return as_ @ Hm.T


def kf_fill(X, H, model="ll", trusted=None, r_mode="auto", chunk=CHUNK, ovl=OVL):
    """multivariate state-space smoother fill (see module doc). r_mode 'auto' | 0 (R = 0)"""
    X = np.asarray(X, np.float64)
    H = np.asarray(H, bool)
    vis = ~H & np.isfinite(X)
    T, C = X.shape
    base = lin_fill(X, H)
    act = np.array([vis[:, c].sum() >= 16 and np.nanstd(X[vis[:, c], c]) > 0 for c in range(C)])
    if act.sum() == 0 or not H[:, act].any():
        return base
    ci = np.flatnonzero(act)
    Xa = X[:, ci]
    Va = vis[:, ci]
    med = np.array([np.median(Xa[Va[:, j], j]) for j in range(ci.size)])
    sd = np.array([_robust_scale(np.diff(Xa[:, j])[Va[1:, j] & Va[:-1, j]]) for j in range(ci.size)])
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = np.where(Va, (Xa - med) / sd, 0.0)
    V, R, Dr = kf_params(Z, Va, None if trusted is None else np.asarray(trusted, bool)[:, ci])
    Ca = ci.size
    if r_mode == 0 or model == "llt":
        R = np.zeros(Ca) if r_mode == 0 else R
    if model == "ll":
        Q = _psd(V - 2 * np.diag(R))
        F = np.eye(Ca)
        Hm = np.eye(Ca)
    elif model == "llt":
        Q2 = (
            _psd(np.cov(np.diff(Dr, axis=0).T).reshape(Ca, Ca))
            if Dr.shape[0] > 4 * Ca + 10
            else np.eye(Ca)
        )
        Q = np.zeros((2 * Ca, 2 * Ca))
        Q[:Ca, :Ca] = 1e-3 * np.diag(np.diag(Q2))
        Q[Ca:, Ca:] = Q2
        F = np.eye(2 * Ca)
        F[:Ca, Ca:] = np.eye(Ca)
        Hm = np.hstack([np.eye(Ca), np.zeros((Ca, Ca))])
    elif model == "var1":
        if Dr.shape[0] > 4 * Ca + 10:
            D0, D1 = Dr[:-1], Dr[1:]
            A = np.linalg.lstsq(D0, D1, rcond=None)[0].T
            ev = np.max(np.abs(np.linalg.eigvals(A)))
            if ev > 0.95:
                A = A * (0.95 / ev)
            E = D1 - D0 @ A.T
            Qe = _psd(np.cov(E.T).reshape(Ca, Ca))
        else:
            A, Qe = np.zeros((Ca, Ca)), _psd(V)
        Q = np.zeros((2 * Ca, 2 * Ca))
        Q[:Ca, :Ca] = Qe
        Q[:Ca, Ca:] = Qe
        Q[Ca:, :Ca] = Qe
        Q[Ca:, Ca:] = Qe
        F = np.zeros((2 * Ca, 2 * Ca))
        F[:Ca, :Ca] = np.eye(Ca)
        F[:Ca, Ca:] = A
        F[Ca:, Ca:] = A
        Hm = np.hstack([np.eye(Ca), np.zeros((Ca, Ca))])
    else:
        raise ValueError(model)
    k = F.shape[0]
    chunk = chunk if k <= 32 else min(chunk, 2048)
    out = np.array(Z)
    need = H[:, ci].any(1)
    s0 = 0
    while s0 < T:
        e0 = min(T, s0 + chunk)
        if need[s0:e0].any():
            a_, b_ = max(0, s0 - ovl), min(T, e0 + ovl)
            Yc, Oc = Z[a_:b_], Va[a_:b_]
            a0 = np.zeros(k)
            first = np.flatnonzero(Oc.all(1))
            if first.size:
                a0[:Ca] = Yc[first[0]]
            P0 = np.eye(k) * 10.0
            sm = _kf_rts(Yc, Oc, F, Q, Hm, R, a0, P0)
            out[s0:e0] = np.where(Va[s0:e0], Z[s0:e0], sm[s0 - a_ : e0 - a_])
        s0 = e0
    res = np.array(base)
    res[:, ci] = np.where(Va, Xa, out * sd + med)
    return res


FILLS = {
    "lin": lin_fill,
    "cubic": cubic_fill,
    "locquad": locquad_fill,
    "kf_ll": lambda X, H, **k: kf_fill(X, H, "ll", **k),
    "kf_ll0": lambda X, H, **k: kf_fill(X, H, "ll", r_mode=0, **k),
    "kf_llt": lambda X, H, **k: kf_fill(X, H, "llt", **k),
    "kf_var1": lambda X, H, **k: kf_fill(X, H, "var1", **k),
}


# ------------------------------------------------------------------------------------------------ soft decision
def soft_weights(x, f, rowmask, prior, sigma_f, h0="gauss", pool="cell", obs=None, cap=None, clip=None):
    """x, f (T, C) (same units); rowmask (T,) accepted rows; prior (T,) row prior p; sigma_f (C,) hole error of the 1-3
    bucket -> (w (T, C) posterior 'corrupted' on accepted-row observed cells (0 elsewhere), info)"""
    x = np.asarray(x, np.float64)
    f = np.asarray(f, np.float64)
    obs = np.isfinite(x) if obs is None else (np.asarray(obs, bool) & np.isfinite(x))
    T, C = x.shape
    m = np.asarray(rowmask, bool)[:, None] & obs
    r = np.where(m, x - f, 0.0)
    sf = np.maximum(
        np.broadcast_to(np.asarray(sigma_f, np.float64), (T, C)), 1e-12
    )  # (C,) or per cell (T, C)
    se2 = np.zeros(C)
    for c in range(C):
        rc = r[m[:, c], c]
        sc = float(np.median(sf[m[:, c], c])) if rc.size else float(np.median(sf[:, c]))
        se2[c] = max(np.median(rc * rc) / 0.4549 - sc**2, sc**2) if rc.size else sc ** 2
    s1 = np.sqrt(se2[None, :] + sf**2)
    if h0 == "t3":
        from scipy.stats import t as _t

        l0 = _t.logpdf(r / sf, 3) - np.log(sf)
    else:
        l0 = -0.5 * (r / sf) ** 2 - np.log(sf)
    l1 = -0.5 * (r / s1) ** 2 - np.log(s1)
    llr = np.where(m, l1 - l0, 0.0)
    if clip:  # per-cell LLR clipped to +-clip (a few misfit channels cannot decide a row)
        llr = np.clip(llr, -float(clip), float(clip))
    pr = np.clip(np.asarray(prior, np.float64), 1e-6, 1 - 1e-6)
    if pool == "row":
        L = np.clip(llr.sum(1), -700, 700)
        wr = 1.0 / (1.0 + np.exp(-(np.log(pr / (1 - pr)) + L)))
        w = np.where(m, wr[:, None], 0.0)
    else:
        L = np.clip(llr, -700, 700)
        w = np.where(m, 1.0 / (1.0 + np.exp(-(np.log(pr / (1 - pr))[:, None] + L))), 0.0)
    ncap = 0
    if cap:  # implausible fill: |x - f| beyond cap x the H1 sd -> keep x
        bad = m & (np.abs(r) > float(cap) * s1)
        w = np.where(bad, 0.0, w)
        ncap = int(bad.sum())
    return w, dict(
        sigma_f=sf.tolist(),
        s_e=np.sqrt(se2).tolist(),
        mean_w=float(w[m].mean()) if m.any() else None,
        n_cap=ncap,
        kept_share=float((w[m] < 0.5).mean()) if m.any() else None,
    )


# ------------------------------------------------------------------------------------------------ engine hook
def row_holes(
    ctx, xw, hid, rowm, M0, fz, n_per=240, buckets=((1, 3), (4, 15))
):  # n_per: seeder plan size (cycled over 4 length buckets)
    """whole-row holes at the selfcheck_common seeder's hole positions inside the row-trusted region (every observed
    channel trusted, not hidden, not an accepted row) -> (Hh (T, C) bool, list of (s, e))"""
    from .selfcheck_common import trusted_mask, plan

    T, C = xw.shape
    pi = getattr(ctx, "pi", None)
    pi = np.ones((T, C)) if pi is None else np.asarray(pi, np.float64)
    lf3 = None
    try:
        if fz is not None and fz.path:
            z = np.load(fz.path)
            lf3 = np.asarray(z["lfdr_J3"], np.float64) if "lfdr_J3" in z.files else None
    except Exception:
        lf3 = None
    acc = np.asarray(hid, bool) | np.asarray(rowm, bool)[:, None]
    obs = np.asarray(ctx.obs, bool)
    xin = np.where(obs, xw, np.nan)
    out = []

    # rows with no hidden / accepted / M1 cell (pi and the J3 guard dropped)
    for lvl, tr in (
        ("strict", lambda: trusted_mask(xin, pi, acc, lf3, M0)),
        ("rows", lambda: trusted_mask(xin, pi, acc, None, M0, pi_min=-1.0)),
    ):
        trm = tr()
        trow = (trm | ~obs).all(1) & obs.any(1)
        F = plan(
            np.where(trow[:, None], np.nan_to_num(xw[:, :1]), np.nan),
            trow[:, None],
            "hole",
            str(ctx.run_id),
            channels=[0],
            n_per=n_per,
        )
        out = []
        taken = np.zeros(T, bool)
        for f in F:
            L = f.e - f.s
            if any(lo <= L <= hi for lo, hi in buckets) and not taken[max(0, f.s - L) : f.e + L].any():
                out.append((f.s, f.e))
                taken[f.s : f.e] = True
        if len(out) >= MIN_ROW_HOLES:
            break
    ROW_HOLE_LEVEL[0] = lvl + (
        "" if lf3 is not None else "/noJ3"
    )  # J3 guard evidence found in the judge cache or not
    Hh = np.zeros((T, C), bool)
    for a, b in out:
        Hh[a:b] = True
    return Hh & np.asarray(ctx.obs, bool), out


def engine_rows(cfg_fill, cfg_soft, ctx, xw, hid, rws, g_fill, ff, fill_fn, sn, M0, fz):

    import time

    t0 = time.time()
    xw = np.asarray(xw, np.float64)
    obs = np.asarray(ctx.obs, bool)
    T, C = xw.shape
    rowm = np.zeros(T, bool)
    prior = np.zeros(T)
    for a, b, p in zip(
        np.asarray(rws[0]).tolist(), np.asarray(rws[1]).tolist(), np.asarray(rws[2]).tolist()
    ):
        rowm[a:b] = True
        prior[a:b] = p
    info = dict(rows=int(rowm.sum()))
    g = np.array(g_fill, np.float64)
    last = getattr(fill_fn, "last", None)
    cf0 = cfg_fill if isinstance(cfg_fill, dict) else {}
    if cf0.get("hide") == "rows":  # rows filled with H = unobserved u accepted rows (M1 visible)
        hid = ~obs | rowm[:, None]
        g = np.where(rowm[:, None] & obs, np.asarray(sn(ff(hid)), np.float64), g)
        if last is not None:
            fill_fn.last = last
        info["hide"] = "rows"
    Hh, holes = row_holes(
        ctx,
        xw,
        hid,
        rowm,
        M0,
        fz,
        n_per=int((cfg_fill or {}).get("n_plan", 240)) if isinstance(cfg_fill, dict) else 240,
    )
    info["holes"] = len(holes)
    info["hole_level"] = ROW_HOLE_LEVEL[0]
    if cf0.get("_holes_fb") is not None and len(holes) < int(cf0.get("min_runs", 30)):
        Hh, holes = cf0[
            "_holes_fb"
        ]  # the relaxed row-aligned holes of trackA_fill.row_holes_d (trusted cells)
        info["holes_fb"] = len(holes)
    gh = np.asarray(sn(ff(hid | Hh)), np.float64) if Hh.any() else None
    if last is not None:
        fill_fn.last = last
    sse_cur = (
        np.array([np.sum((xw[Hh[:, c], c] - gh[Hh[:, c], c]) ** 2) for c in range(C)])
        if gh is not None
        else np.zeros(C)
    )
    nh = Hh.sum(0)
    if cfg_fill and (not isinstance(cfg_fill, dict) or cfg_fill.get("cands")):
        cf = cfg_fill if isinstance(cfg_fill, dict) else {"cands": [str(cfg_fill)]}
        xin = np.where(obs, xw, np.nan)
        best = sse_cur.copy()
        pick = np.full(C, "", object)
        preds = {}
        for nm in cf.get("cands", ["kf_ll"]):
            fn = FILLS[nm]
            kh = fn(xin, hid | Hh | ~obs)
            sse = np.array([np.sum((xw[Hh[:, c], c] - kh[Hh[:, c], c]) ** 2) for c in range(C)])
            info.setdefault("sse_ratio", {})[nm] = [
                round(float(a / b), 4) if b > 0 else None for a, b in zip(sse, sse_cur)
            ]
            better = (
                (nh >= int(cf.get("min_holes", 10)))
                & (len(holes) >= int(cf.get("min_runs", 0)))
                & (sse < best * (1.0 - float(cf.get("margin", 0.0))))
            )
            if better.any():
                preds[nm] = fn(xin, hid | ~obs)
                best = np.where(better, sse, best)
                pick = np.where(better, nm, pick)
                gh = np.where(
                    better[None, :], kh, gh
                )  # hole predictions of the final per-channel choice
        for nm, pr_ in preds.items():
            use = pick == nm
            g = np.where(rowm[:, None] & obs & use[None, :], np.asarray(sn(pr_), np.float64), g)
        sse_cur = best
        info["fill_pick"] = {str(c): str(pick[c]) for c in range(C) if pick[c]}
    if cfg_soft:
        cs = cfg_soft if isinstance(cfg_soft, dict) else {}
        sig_f = np.sqrt(sse_cur / np.maximum(nh, 1))
        if not (nh >= 10).any():  # no whole-row hole evidence: no soft decision
            info["soft"] = "no_holes"
            info["seconds"] = round(time.time() - t0, 1)
            return g, rws, info
        sig_f = np.where(nh >= 10, sig_f, np.nanmedian(np.where(nh >= 10, sig_f, np.nan)))
        if cs.get("sigf") == "bucket":  # sigma_f of the hole bucket of the accepted run's length
            hb = np.zeros((T, C), bool)
            for a_, b_ in holes:
                if b_ - a_ >= 4:
                    hb[a_:b_] = True
            hb &= Hh
            sfb = []
            for msk in (Hh & ~hb, hb):
                n_ = msk.sum(0)
                e_ = np.array([np.sum((xw[msk[:, c], c] - gh[msk[:, c], c]) ** 2) for c in range(C)])
                sfb.append(np.where(n_ >= 10, np.sqrt(e_ / np.maximum(n_, 1)), sig_f))
            sfb[1] = np.maximum(sfb[1], sfb[0])
            rl = np.zeros(T, np.int64)
            d_ = np.diff(np.r_[0, rowm.astype(np.int8), 0])
            for a_, b_ in zip(np.flatnonzero(d_ == 1), np.flatnonzero(d_ == -1)):
                rl[a_:b_] = b_ - a_
            sig_f = np.where((rl >= 4)[:, None], sfb[1][None, :], sfb[0][None, :])
            info["sigma_f_bucket_med"] = [float(np.median(sfb[0])), float(np.median(sfb[1]))]
        w, si = soft_weights(
            xw,
            g,
            rowm,
            prior,
            sig_f,
            h0=cs.get("h0", "gauss"),
            pool=cs.get("pool", "cell"),
            obs=obs,
            cap=cs.get("cap"),
            clip=cs.get("clip"),
        )
        m = rowm[:, None] & obs
        g = np.where(m, np.asarray(sn(xw + w * (g - xw)), np.float64), g)
        if cs.get("p1", True):  # the posterior replaces the row's soft write-back weight
            rws = (rws[0], rws[1], np.ones(len(rws[0])))
        info.update(
            soft={k: v for k, v in si.items() if k in ("mean_w", "kept_share", "n_cap")},
            sigma_f_med=float(np.median(sig_f)),
            s_e_med=float(np.median(si["s_e"])),
        )
    info["seconds"] = round(time.time() - t0, 1)
    return g, rws, info


# ------------------------------------------------------------------------------------------------ S2 ensemble registration
def register_s3(register):
    """S2 pullback_ens registration (param pullback_ens {"register": ["part_c2.s3_trackA:register_s3"]}): state-space smoother
    candidates kf_llt (local linear trend) and kf_var1 (increment VAR(1)); fn(ens, Xs, H) -> (T, C) scaled prediction
    """

    def mk(model):
        def fn(ens, Xs, H):
            obs = np.asarray(ens.ctx.obs, bool)
            X = np.where(obs, np.asarray(Xs, np.float64), np.nan)
            return kf_fill(X, np.asarray(H, bool) | ~obs, model)

        return fn

    register("kf_llt", mk("llt"))
    register("kf_var1", mk("var1"))


# ------------------------------------------------------------------------------------------------ row runs
def split_runs(lf, thr, max_len, factors=(0.1, 0.01)):

    lf = np.asarray(lf, np.float64)
    if isinstance(factors, (int, float)):
        factors = (float(factors),)
    out = []

    def rec(a, b, t, fs):
        hot = np.isfinite(lf[a:b]) & (lf[a:b] < t)
        d = np.diff(np.r_[0, hot.astype(np.int8), 0])
        for s, e in zip(np.flatnonzero(d == 1) + a, np.flatnonzero(d == -1) + a):
            if e - s <= max_len:
                out.append((int(s), int(e)))
            elif fs:
                rec(s, e, thr * fs[0], fs[1:])

    rec(0, len(lf), float(thr), list(factors))
    out.sort()
    return np.asarray(out, np.int64).reshape(-1, 2)
