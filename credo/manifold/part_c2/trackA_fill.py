import numpy as np

from . import s3_trackA as S3

DISC_MAXV = 20
DISC_TOPK = 5
DISC_COVER = 0.95


# ------------------------------------------------------------------------------------------------ A's interface
def _ne():
    try:
        from . import natural_event as NE  # A's file, copied read-only into this tree when delivered

        return NE
    except Exception:
        return None


def disc_channels(xw, obs):
    """user-approved discrete rule: <= 20 distinct observed values, or a few (<= 5) values covering >= 95 % of the time"""
    T, C = xw.shape
    out = np.zeros(C, bool)
    for c in range(C):
        v = xw[obs[:, c], c]
        v = v[np.isfinite(v)]
        if v.size < 10:
            continue
        u, n = np.unique(v, return_counts=True)
        if u.size <= DISC_MAXV or np.sort(n)[::-1][:DISC_TOPK].sum() >= DISC_COVER * v.size:
            out[c] = True
    return out


# ------------------------------------------------------------------------------------------------ row residuals
def lin_resid(xw, obs, rowm):
    """r = x - linear interpolation from the nearest visible rows (rowm rows and unobserved cells not visible; the row
    itself never used); NaN on unobserved cells"""
    T, C = xw.shape
    R = np.full((T, C), np.nan)
    t = np.arange(T)
    for c in range(C):
        v = obs[:, c] & ~rowm & np.isfinite(xw[:, c])
        idx = np.flatnonzero(v)
        if idx.size < 3:
            continue
        o = np.flatnonzero(obs[:, c] & np.isfinite(xw[:, c]))
        li = np.searchsorted(idx, o, "left") - 1  # last visible strictly before
        ri = np.searchsorted(idx, o, "right")  # first visible strictly after
        lv = li >= 0
        rv = ri < idx.size
        L = idx[np.clip(li, 0, idx.size - 1)]
        Rr = idx[np.clip(ri, 0, idx.size - 1)]
        xl, xr = xw[L, c], xw[Rr, c]
        wgt = np.where(lv & rv, (o - L) / np.maximum(Rr - L, 1), 0.0)
        pred = np.where(lv & rv, xl + wgt * (xr - xl), np.where(lv, xl, xr))
        R[o, c] = xw[o, c] - pred
    return R


def _near(rowm, k=1):
    m = np.asarray(rowm, bool).copy()
    for s in range(1, k + 1):
        m[s:] |= rowm[:-s]
        m[:-s] |= rowm[s:]
    return m


def row_model(R, obs, rowm, use, ridge=0.05):
    """(scale (C,), Sigma (Cu, Cu) robust correlation of z on clean rows, ok rows used) for the channels in use"""
    T, C = R.shape
    clean = ~_near(rowm, 1)
    sc = np.ones(C)
    for c in range(C):
        v = R[clean & np.isfinite(R[:, c]), c]
        if v.size >= 20:
            s = 1.4826 * np.median(np.abs(v - np.median(v)))
            sc[c] = s if s > 1e-12 else (np.std(v) if np.std(v) > 1e-12 else 1.0)
    ci = np.flatnonzero(use)
    Z = R[:, ci] / sc[ci]
    ok = clean & np.isfinite(Z).all(1) & (np.abs(np.nan_to_num(Z)) <= 5).all(1)
    if ok.sum() < 5 * max(ci.size, 1) + 20:
        S = np.eye(ci.size)
    else:
        S = np.corrcoef(Z[ok].T).reshape(ci.size, ci.size)
        S = np.where(np.isfinite(S), S, 0.0)
        np.fill_diagonal(S, 1.0)
    S = (1 - ridge) * S + ridge * np.eye(ci.size)
    return sc, S, ci


def row_stat(R, sc, S, ci):
    """u_t = -log10 chi2_sf(z_t' S^-1 z_t, n_t) over the observed channels of ci (NaN when n_t < 2)"""
    from scipy.stats import chi2

    T = R.shape[0]
    Z = R[:, ci] / sc[ci]
    fin = np.isfinite(Z)
    u = np.full(T, np.nan)
    pat = np.packbits(fin, axis=1)
    keys, inv = np.unique(pat, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    for k in range(keys.shape[0]):
        rows = np.flatnonzero(inv == k)
        m = fin[rows[0]]
        n = int(m.sum())
        if n < 2:
            continue
        Si = np.linalg.inv(S[np.ix_(m, m)])
        Zr = Z[np.ix_(rows, np.flatnonzero(m))]
        st = np.einsum("ij,jk,ik->i", Zr, Si, Zr)
        u[rows] = -chi2.logsf(st, n) / np.log(10.0)
    return u


def tail_q(u, cand, q_lo=0.9, q_hi=0.995):
    """exponential-tail extrapolation of the survival of u over the candidate rows -> (q (T,), u_hi, (a, b))"""
    T = u.size
    q = np.ones(T)
    v = u[cand & np.isfinite(u)]
    N = v.size
    if N < 200:
        return q, np.inf, None
    vs = np.sort(v)
    i0, i1 = int(q_lo * N), int(q_hi * N)
    xs = vs[i0:i1]
    surv = 1.0 - np.arange(i0, i1) / N
    if xs.size < 10 or np.ptp(xs) <= 0:
        return q, np.inf, None
    b, a = np.polyfit(xs, np.log(surv), 1)  # log S(u) = a + b u (b < 0)
    if b >= 0:
        return q, np.inf, None
    m = cand & np.isfinite(u)
    cnt = N - np.searchsorted(vs, u[m], "left")  # #{v >= u_t}
    q[m] = np.minimum(1.0, N * np.exp(a + b * u[m]) / np.maximum(cnt, 1))
    return q, float(vs[i1 - 1]), (float(a), float(b))


def _runs(m):
    d = np.diff(np.r_[0, np.asarray(m, np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def coherence(Z, S, runs, var=0.8):
    """per run: (energy share of the standardised deviation in the principal subspace of S, mean cosine to the run mean)"""
    w, U = np.linalg.eigh(S)
    o = np.argsort(w)[::-1]
    w, U = w[o], U[:, o]
    k = int(np.searchsorted(np.cumsum(w) / w.sum(), var) + 1)
    Uk = U[:, :k]
    out = []
    for a, b in runs:
        D = np.nan_to_num(Z[a:b])
        tot = float((D * D).sum())
        if tot <= 0:
            out.append((0.0, 0.0))
            continue
        P = D @ Uk
        sh = float((P * P).sum()) / tot
        mu = D.mean(0)
        nm = np.linalg.norm(mu)
        cs = (
            float(np.mean([(d @ mu) / max(np.linalg.norm(d) * nm, 1e-12) for d in D])) if nm > 0 else 0.0
        )
        out.append((sh, cs))
    return out, k


def _jload(fz, key):
    try:
        if fz is not None and getattr(fz, "path", None):
            z = np.load(fz.path)
            return np.asarray(z[key], np.float64) if key in z.files else None
    except Exception:
        return None
    return None


def rows_adjust(cfg, ctx, xw, rws, max_len=16, fz=None):
    """d_rows hook -> (rws, info).  coh: A's natural_event.row_coherence (share >= thr and persistent -> natural, dropped);
    fallback (A absent): own principal-subspace share of the lin residual + direction consistency.  chi2 / weak rows:
    src 'J2' = rows with the judge file's J2 row lfdr (row mean of min(|z_J2|, 10), log scale, central T3 null) < thr
    (default 0.5) that are not accepted; src 'tail' = own chi-square statistic mean_c min(z_J2^2, 100) with the
    exponential-tail-extrapolated q-value (tail_q).  New rows: runs (<= max_len rows), merged with adjacent accepted runs,
    p = 1 - lfdr (or 1 - q); substantial-change rule: rows whose mean |lin residual| < 0.2 sigma_c are not added.
    """
    cfg = cfg if isinstance(cfg, dict) else {}
    xw = np.asarray(xw, np.float64)
    obs = np.asarray(ctx.obs, bool) & np.isfinite(xw)
    T, C = xw.shape
    rs, re_, rp = [np.asarray(v).copy() for v in rws]
    rowm = np.zeros(T, bool)
    for a, b in zip(rs.tolist(), re_.tolist()):
        rowm[a:b] = True
    NE = _ne()
    disc = disc_channels(xw, obs)
    use = ~disc & (obs.sum(0) >= 50)
    info = dict(n_in=int(len(rs)), disc=np.flatnonzero(disc).tolist(), A=NE is not None)
    R = lin_resid(xw, obs, rowm)
    # ---- coherence: drop natural system-level runs
    ch = cfg.get("coh")
    on_acc = (
        ch is not None
        and ch is not False
        and (ch if isinstance(ch, dict) else {}).get("apply_to", "acc") in ("acc", "all")
    )
    if on_acc and len(rs):
        ch = ch if isinstance(ch, dict) else {}
        thr = float(ch.get("thr", 0.7))
        keep = np.ones(len(rs), bool)
        if NE is not None and ch.get("src", "A") == "A":
            n_err = 0
            for i, (a, b) in enumerate(zip(rs.tolist(), re_.tolist())):
                try:
                    r = NE.row_coherence(ctx, int(a), int(b))
                    if (
                        r is not None
                        and float(r.get("share", 0.0)) >= thr
                        and bool(r.get("persistent", False))
                    ):
                        keep[i] = False
                except Exception:
                    n_err += 1
            info["coh_src"] = "A"
            info["coh_err"] = n_err
        elif use.sum() >= 2:
            sc, S, ci = row_model(R, obs, rowm, use, float(cfg.get("ridge", 0.05)))
            co, k = coherence(
                R[:, ci] / sc[ci], S, list(zip(rs.tolist(), re_.tolist())), float(ch.get("var", 0.8))
            )
            per, cmin = int(ch.get("persist", 2)), float(ch.get("cos", 0.5))
            for i, ((sh, cs), a, b) in enumerate(zip(co, rs.tolist(), re_.tolist())):
                if sh >= thr and (b - a) >= per and cs >= cmin:
                    keep[i] = False
            info["coh_src"] = "own"
            info["coh_k"] = k
        info["n_coh_drop"] = int((~keep).sum())
        rs, re_, rp = rs[keep], re_[keep], rp[keep]
        rowm = np.zeros(T, bool)
        for a, b in zip(rs.tolist(), re_.tolist()):
            rowm[a:b] = True
    # ---- weak-row recall
    cq = cfg.get("chi2")
    if cq is not None and cq is not False:
        cq = cq if isinstance(cq, dict) else {}
        src = cq.get("src", "J2")
        lfw = None
        if src == "J2":
            lfw = _jload(fz, "row_lfdr_J2")
            if lfw is None or lfw.shape[0] != T:
                info["chi2"] = "no_J2"
                lfw = None
            else:
                lfw = np.where(np.isfinite(lfw), lfw, 1.0)
                new = ~rowm & (lfw < float(cq.get("thr", 0.5))) & (obs.sum(1) >= 2)
        else:
            z = _jload(fz, "z_J2")
            if z is None or z.shape != (T, C):
                info["chi2"] = "no_zJ2"
            else:
                z2 = np.minimum(np.where(obs, z, np.nan) ** 2, float(cq.get("cap", 100.0)))
                n = np.isfinite(z2).sum(1)
                u = np.log(np.maximum(np.nansum(z2, 1) / np.maximum(n, 1), 1e-12))
                cand = ~rowm & (n >= 2)
                q, u_hi, ab = tail_q(u, cand, float(cq.get("q_lo", 0.9)), float(cq.get("q_hi", 0.995)))
                lfw = q
                new = cand & (q <= float(cq.get("alpha", 0.05))) & (u > u_hi)
                info.update(chi2_fit=ab, u_hi=u_hi)
        if lfw is not None:
            sdc = np.array(
                [
                    (
                        1.4826 * np.median(np.abs(xw[obs[:, c], c] - np.median(xw[obs[:, c], c])))
                        if obs[:, c].sum() > 10
                        else 1.0
                    )
                    for c in range(C)
                ]
            )
            sdc = np.where(sdc > 1e-12, sdc, 1.0)
            ci = np.flatnonzero(use) if use.any() else np.arange(C)
            with np.errstate(all="ignore"):
                big = np.nan_to_num(np.nanmean(np.abs(R[:, ci]) / sdc[ci], 1)) >= float(
                    cq.get("min_corr", 0.2)
                )  # 0.2 sigma_c rule
            info["n_small_drop"] = int((new & ~big).sum())
            new &= big
            if (
                ch is not None
                and ch is not False
                and (ch if isinstance(ch, dict) else {}).get("apply_to", "acc") in ("new", "all")
                and NE is not None
                and new.any()
            ):  # natural (coherent + persistent) weak rows are not added
                thr_c = float((ch if isinstance(ch, dict) else {}).get("thr", 0.7))
                s3_, e3_ = _runs(new)
                n_nat = 0
                for a, b in zip(s3_.tolist(), e3_.tolist()):
                    try:
                        r = NE.row_coherence(ctx, int(a), int(b))
                        if (
                            r is not None
                            and float(r.get("share", 0.0)) >= thr_c
                            and bool(r.get("persistent", False))
                        ):
                            new[a:b] = False
                            n_nat += 1
                    except Exception:
                        pass
                info["n_new_natural"] = n_nat
            info["n_new_rows"] = int(new.sum())
            if new.any():
                pr = np.zeros(T)
                pr[new] = 1.0 - lfw[new]
                for a, b, p in zip(rs.tolist(), re_.tolist(), rp.tolist()):
                    pr[a:b] = np.maximum(pr[a:b], p)
                s2, e2 = _runs(rowm | new)
                ns, ne_, npp = [], [], []
                for a, b in zip(s2.tolist(), e2.tolist()):
                    if b - a > max_len and not rowm[a:b].any():
                        continue
                    ns.append(a)
                    ne_.append(b)
                    npp.append(float(np.max(pr[a:b])) if rowm[a:b].any() else float(np.min(pr[a:b])))
                rs, re_, rp = (
                    np.asarray(ns, np.int64),
                    np.asarray(ne_, np.int64),
                    np.asarray(npp, np.float64),
                )
    info["n_out"] = int(len(rs))
    return (rs, re_, rp), info


# ------------------------------------------------------------------------------------------------ fill selection
def row_holes_d(ctx, xw, hid, rowm, M0, fz, n_per=600, buckets=((1, 3), (4, 15)), frac=0.8):
    """row-aligned holes: rows with >= frac of the observed channels trusted, no accepted row within +-L -> (Hh (T, C) bool
    whole rows of the holes, Ev (T, C) bool trusted cells scored, holes)"""
    from .selfcheck_common import trusted_mask, plan

    T, C = xw.shape
    pi = getattr(ctx, "pi", None)
    pi = np.ones((T, C)) if pi is None else np.asarray(pi, np.float64)
    obs = np.asarray(ctx.obs, bool)
    acc = np.asarray(hid, bool) | np.asarray(rowm, bool)[:, None]
    xin = np.where(obs, xw, np.nan)
    trm = trusted_mask(xin, pi, acc, None, M0, pi_min=-1.0)
    no = obs.sum(1)
    trow = ((trm & obs).sum(1) >= frac * np.maximum(no, 1)) & (no > 0) & ~np.asarray(rowm, bool)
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
    rr = np.asarray(rowm, bool)
    for f in F:
        L = f.e - f.s
        if (
            any(lo <= L <= hi for lo, hi in buckets)
            and not taken[max(0, f.s - L) : f.e + L].any()
            and not rr[max(0, f.s - L) : f.e + L].any()
        ):
            out.append((f.s, f.e))
            taken[f.s : f.e] = True
    Hh = np.zeros((T, C), bool)
    for a, b in out:
        Hh[a:b] = True
    Hh &= obs
    return Hh, Hh & trm, out


def ml_fill_fn(xw, obs, H, d, ks=(4, 8, 16, 32)):
    """M-L delay-embedded EM fill refitted with H unobserved -> {k: (T, C) scaled prediction}"""
    from . import s2_manifold as SM

    vis = obs & ~H & np.isfinite(xw)
    med, sd = SM.standardize(np.where(vis, xw, np.nan), vis, obs)
    Z = (xw - med) / sd
    mdl = SM.LinModel(np.where(vis, Z, np.nan), vis, d, seed=7, n_sub=8000)
    return {k: mdl.fill(np.where(vis, Z, np.nan), vis, k) * sd + med for k in ks if k <= mdl.kmax}


def engine_rows_d(cfg, cfg_fill, cfg_soft, ctx, xw, hid, rws, g_fill, ff, fill_fn, sn, M0, fz):

    import time

    t0 = time.time()
    cfg = cfg if isinstance(cfg, dict) else {}
    xw = np.asarray(xw, np.float64)
    obs = np.asarray(ctx.obs, bool)
    T, C = xw.shape
    rowm = np.zeros(T, bool)
    for a, b in zip(np.asarray(rws[0]).tolist(), np.asarray(rws[1]).tolist()):
        rowm[a:b] = True
    info = dict(rows=int(rowm.sum()))
    g = np.array(g_fill, np.float64)
    last = getattr(fill_fn, "last", None)
    cf = cfg_fill if isinstance(cfg_fill, dict) else {}
    margin, min_h, min_r = (
        float(cfg.get("margin", 0.1)),
        int(cfg.get("min_holes", 30)),
        int(cfg.get("min_runs", 30)),
    )
    npl = int(cfg.get("n_plan", cf.get("n_plan", 600)))
    Hh, holes = S3.row_holes(
        ctx, xw, hid, rowm, M0, fz, n_per=npl
    )  # v6's strict whole-row holes (the S3 step's own)
    Ev, src = Hh, "strict"
    if len(holes) < min_r:  # too few: relaxed row-aligned holes (>= frac trusted channels)
        Hh, Ev, holes = row_holes_d(
            ctx, xw, hid, rowm, M0, fz, n_per=npl, frac=float(cfg.get("frac", 0.8))
        )
        src = "relaxed"
    info["holes"] = len(holes)
    info["hole_src"] = src
    pick = np.full(C, "", object)
    if Hh.any() and len(holes) >= min_r:
        gh = np.asarray(sn(ff(hid | Hh)), np.float64)
        if last is not None:
            fill_fn.last = last
        half = np.zeros(T, np.int8)
        for i, (a, b) in enumerate(holes):
            half[a:b] = 1 + (i % 2)
        E = [Ev, Ev & (half == 1)[:, None], Ev & (half == 2)[:, None]]
        sse_of = lambda P: np.array(
            [[np.sum((xw[e[:, c], c] - P[e[:, c], c]) ** 2) for c in range(C)] for e in E]
        )
        cur = sse_of(gh)
        nh = Ev.sum(0)
        disc = disc_channels(xw, obs & np.isfinite(xw))
        best = cur[0].copy()
        preds = {}
        xin = np.where(obs, xw, np.nan)
        for nm in cfg.get("cands", ["lin", "locquad", "kf_var1", "kf_llt"]):
            if nm.startswith("ml_d"):
                d = int(nm[4:])
                try:
                    kh_all = ml_fill_fn(xw, obs, hid | Hh | ~obs, d)
                except Exception as ex:
                    info.setdefault("err", []).append(f"{nm}: {ex!r}"[:200])
                    continue
                ses = {k: sse_of(v) for k, v in kh_all.items()}
                kb = min(ses, key=lambda k: ses[k][1].sum())  # rank chosen on half 1 only
                sse = ses[kb]
                fn = (lambda d_, kb_: (lambda: ml_fill_fn(xw, obs, hid | ~obs, d_, ks=(kb_,))[kb_]))(
                    d, kb
                )
            else:
                f_ = S3.FILLS[nm]
                sse = sse_of(f_(xin, hid | Hh | ~obs))
                fn = (lambda f2: (lambda: f2(xin, hid | ~obs)))(f_)
            info.setdefault("sse_ratio", {})[nm] = [
                round(float(a / b), 4) if b > 0 else None for a, b in zip(sse[0], cur[0])
            ]
            hf = float(cfg.get("half_tol", 1.0))  # each half: SSE <= half_tol x the current one
            better = (
                ~disc
                & (nh >= min_h)
                & (sse[0] < cur[0] * (1.0 - margin))
                & (sse[1] <= cur[1] * hf)
                & (sse[2] <= cur[2] * hf)
                & (sse[0] < best)
            )
            if better.any():
                preds[nm] = fn
                best = np.where(better, sse[0], best)
                pick = np.where(better, nm, pick)
        for nm, fn in preds.items():
            use = pick == nm
            if use.any():
                g = np.where(rowm[:, None] & obs & use[None, :], np.asarray(sn(fn()), np.float64), g)
    info["fill_pick"] = {str(c): str(pick[c]) for c in range(C) if pick[c]}
    info["seconds"] = round(time.time() - t0, 1)
    if cfg_fill or cfg_soft:  # v6's S3 step on top (bit-identical when nothing was picked)
        cf2 = cfg_fill
        if (
            cfg.get("s3_fallback")
            and isinstance(cfg_fill, dict)
            and src == "relaxed"
            and len(holes) >= min_r
        ):  # v6's S3 step lacks strict holes ->
            cf2 = dict(
                cfg_fill, _holes_fb=(Ev, holes)
            )  # it uses these relaxed row-aligned holes (trusted cells) instead
        if cfg.get("s3_cands") is not None and isinstance(
            cf2, dict
        ):  # replace v6's S3 candidate list (e.g. [] = only the
            cf2 = dict(
                cf2, cands=list(cfg["s3_cands"])
            )  # cross-fitted picks above; S3 then only does its soft decision)
        g, rws, info["s3"] = S3.engine_rows(
            cf2, cfg_soft, ctx, xw, hid, rws, g if info["fill_pick"] else g_fill, ff, fill_fn, sn, M0, fz
        )
    return g, rws, info


# ------------------------------------------------------------------------------------------------ missing fill (q1, S6 mis)
def mis_extra(cfg, fill_fn=None):
    """d_mis -> S6 extra_mis: registered missing-fill candidates (state-space smoothers / local quadratic of s3_trackA.FILLS,
    whole matrix, cached per visible mask) + the replacement rule '_new': a new candidate replaces the v6 bucket choice only
    when (i) its summed S6 hole SSE < (1 - margin) x that of v6's choice on >= min_holes holes carrying both, and (ii) on
    ROW-ALIGNED holes (D8: every channel hidden together, selfcheck_common seeder positions in fully observed trusted rows;
    real gaps are mostly row-aligned) of the same length bucket its SSE < (1 - margin) x min(lin, completion forward) on
    >= min_holes holes ('prep' is called by s6_stuck_mis.apply with the scaled matrix)."""
    cfg = cfg if isinstance(cfg, dict) else {}
    names = list(cfg.get("cands", ["kf_var1"]))
    cache = {}

    def mk(nm):
        def fn(X, vis, H, c, s, e):
            hit = cache.get(nm)
            if hit is None or hit[0] is not vis:
                Xin = np.where(vis, X, np.nan)
                pr = np.asarray(S3.FILLS[nm](Xin, ~np.asarray(vis, bool)), np.float64)
                if not np.isfinite(pr).all() or np.nanmax(np.abs(pr)) > 1e6:
                    pr = None  # numerically broken smoother (e.g. KF-LLT on PSM): no candidate
                cache[nm] = (vis, pr)
                hit = cache[nm]
            return None if hit[1] is None else hit[1][s:e, c]

        return fn

    new = dict(
        names=names,
        margin=float(cfg.get("margin", 0.1)),
        min_holes=int(cfg.get("min_holes", 30)),
        approve={},
        info={},
    )

    def prep(X, obs, tr, rel, bkt):
        from .selfcheck_common import plan

        T, C = X.shape
        trow = (np.asarray(tr, bool) & obs).all(1)
        F = plan(
            np.where(trow[:, None], np.nan_to_num(X[:, :1]), np.nan),
            trow[:, None],
            "hole",
            str(rel) + "|d_mis",
            channels=[0],
            n_per=int(cfg.get("n_plan", 400)),
        )
        taken = np.zeros(T, bool)
        holes = []
        for f in F:
            if not taken[max(0, f.s - 2) : f.e + 2].any():
                holes.append((f.s, f.e))
                taken[f.s : f.e] = True
        if not holes:
            return
        H = ~obs | taken[:, None]
        Xin = np.where(H, np.nan, X)
        P = {"lin": S3.lin_fill(Xin, H)}
        if fill_fn is not None:
            P["ghat"] = np.asarray(fill_fn(Xin, H), np.float64)
        for nm in names:
            P[nm] = np.asarray(S3.FILLS[nm](Xin, H), np.float64)
        Ev = taken[:, None] & obs
        for b in sorted(set(bkt(e - s) for s, e in holes)):
            rows = np.zeros(T, bool)
            hb = [(s, e) for s, e in holes if bkt(e - s) == b]
            for s, e in hb:
                rows[s:e] = True
            m = Ev & rows[:, None]
            sse = {k: float(np.nansum((v[m] - X[m]) ** 2)) for k, v in P.items()}
            ref = min(sse[k] for k in ("lin", "ghat") if k in sse)
            new["info"][str(b)] = dict(n=len(hb), **{k: round(v, 3) for k, v in sse.items()})
            for nm in names:
                new["approve"][(b, nm)] = bool(
                    len(hb) >= new["min_holes"]
                    and np.isfinite(sse[nm])
                    and sse[nm] < (1.0 - new["margin"]) * ref
                )

    new["prep"] = prep
    out = {nm: mk(nm) for nm in names}
    out["_new"] = new
    return out


def mis_keep_old(nm, recs, cv, new, pick, bucket=None):
    """the replacement rule of mis_extra for one missing run -> the name to use"""
    if not new or nm not in new["names"]:
        return nm
    old = pick(recs, set(cv) - set(new["names"]))
    if old is None:
        return None
    both = [r for r in recs if nm in r and old in r]
    if len(both) < new["min_holes"] or not sum(r[nm] for r in both) < (1.0 - new["margin"]) * sum(
        r[old] for r in both
    ):
        return old
    if bucket is not None and not new["approve"].get((bucket, nm), False):
        return old
    return nm
