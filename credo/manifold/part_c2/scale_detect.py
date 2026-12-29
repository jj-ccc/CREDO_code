import os
import numpy as np

DEF = dict(
    types=("drift",),
    q1_types=("drift",),
    cand="both",
    bs=8,
    pen=1.0,
    maxmerge=4,
    minL=64,
    minL_lvl=16,
    pad=8,
    fpc=0.5,
    qlo=0.5,
    qhi=0.9,
    rev=True,
    r2_min=0.5,
    sign_min=0.8,
    sub=0.2,
    nat_max=0.0,
    nat_g=0.2,
    n_hole=40,
    preds=("vae", "lin", "quad", "ml"),
    max_layers=10,
    offset_fix="median",
    k_edge=8,
    fill_miss=True,
    gain_lo=0.5,
    gain_hi=2.0,
    max_frac=0.3,
    guard="natural",
    confirm=0.85,
    quad_max=256,
    ntest="seg",
    ret_min=0.0,
    bal=0.5,
    confirm_hi=2.0,
    ctx_maxL=128,
    ctx_expl=0.5,
    cov_max=0.5,
    wb="pred",
    wb_lvl="pred",
    expl_max=0.5,
    keep_flagged=True,
    fwide=False,
    ml_min=0.5,
    sync_max=0,
    mirror=1.0,
    third="ml_flank",
    flag_max=0.2,
    stuck_run=16,
    maxL=None,
)


# --------------------------------------------------------------------------------------------------- guard
def is_discrete(x, ok):
    v = x[ok]
    if v.size < 16:
        return False
    u, n = np.unique(v, return_counts=True)
    if u.size <= 20:
        return True
    top = np.sort(n)[::-1][:5].sum()
    return bool(top >= 0.95 * v.size)


def _natural(ctx, art):
    """A's natural_event module (copied read-only into this tree) or None"""
    try:
        from . import natural_event as NE

        return NE
    except Exception:
        return None


# --------------------------------------------------------------------------------------------------- predictors
def _flank_idx(ok, a, b, K):
    T = ok.shape[0]
    L = np.arange(max(0, a - K), a)
    R = np.arange(b, min(T, b + K))
    return L[ok[L]], R[ok[R]]


def pred_lin(x, ok, a, b, k=8):
    """linear between the left / right flank means (k observed cells each side); one side only -> constant"""
    iL, iR = _flank_idx(ok, a, b, 4 * k)
    iL, iR = iL[-k:], iR[:k]
    t = np.arange(a, b, dtype=float)
    if iL.size and iR.size:
        tl, tr_ = iL.mean(), iR.mean()
        yl, yr = x[iL].mean(), x[iR].mean()
        return yl + (yr - yl) * (t - tl) / max(tr_ - tl, 1.0)
    if iL.size or iR.size:
        return np.full(b - a, x[iL if iL.size else iR].mean())
    return np.full(b - a, np.nan)


def pred_quad(x, ok, a, b):
    """local quadratic fitted on the flanks (K = min(max(16, L), 64) cells each side)"""
    L = b - a
    K = int(min(max(16, L), 64))
    iL, iR = _flank_idx(ok, a, b, K)
    idx = np.r_[iL, iR]
    if idx.size < 6 or not (iL.size and iR.size):
        return pred_lin(x, ok, a, b)
    c0 = 0.5 * (a + b)
    sc = max(L, K)
    tt = (idx - c0) / sc
    A = np.stack([np.ones_like(tt), tt, tt * tt], 1)
    co, *_ = np.linalg.lstsq(A, x[idx], rcond=None)
    t = (np.arange(a, b) - c0) / sc
    return co[0] + co[1] * t + co[2] * t * t


def bucket(L):
    return 0 if L < 64 else 1


def choose_preds(X, ok, tr, fill_fn, bh, ml_pred, rel, cfg):
    """seeded holes (selfcheck_common 'hole', buckets 16-63 / 64-256) -> per (channel, bucket) RMSE of each predictor;
    -> (best {(c, b): name}, rmse {(c, b): {name: rmse}})"""
    from .selfcheck_common import plan, batches

    T, C = X.shape
    Xh = np.where(tr, X, np.nan)
    F = [
        f
        for f in plan(np.where(ok, X, np.nan), tr, "hole", rel, n_per=int(cfg["n_hole"]))
        if f.e - f.s >= 16
    ]
    err = {}
    names = [
        n
        for n in cfg["preds"]
        if not (n == "ml" and ml_pred is None) and not (n == "vae" and fill_fn is None)
    ]
    for bt in batches(F, gap=2 * cfg["pad"] + 8):
        g = None
        if "vae" in names:
            hid = bh.copy()
            for f in bt:
                hid[f.s : f.e, f.c] = True
            g = fill_fn(X, hid)
        for f in bt:
            c, s, e = f.c, f.s, f.e
            o = ok[s:e, c]
            if o.sum() < 4:
                continue
            okc = ok[:, c].copy()
            okc[s:e] = False
            P = {}
            for n in names:
                if n == "vae":
                    P[n] = np.asarray(g[s:e, c], float)
                elif n == "lin":
                    P[n] = pred_lin(X[:, c], okc, s, e)
                elif n == "quad":
                    P[n] = pred_quad(X[:, c], okc, s, e)
                elif n == "ml":
                    P[n] = ml_pred[s:e, c]
            for n, p in P.items():
                d = (X[s:e, c] - p)[o]
                d = d[np.isfinite(d)]
                if d.size:
                    err.setdefault((c, bucket(e - s)), {}).setdefault(n, []).append(
                        float(np.mean(d * d))
                    )
    best, rm = {}, {}
    for k, D in err.items():
        r = {n: float(np.sqrt(np.mean(v))) for n, v in D.items() if len(v) >= 3}
        if r:
            rm[k] = r
            best[k] = min(r, key=r.get)
    return best, rm


def _pred_one(X, ok, ml_pred, c, s, e, n, pad):
    T = X.shape[0]
    a, b = max(0, s - pad), min(T, e + pad)
    okc = ok[:, c].copy()
    okc[a:b] = False
    if n == "ml":
        return ml_pred[s:e, c]
    if n == "lin":
        return pred_lin(X[:, c], okc, a, b)[s - a : e - a]
    return pred_quad(X[:, c], okc, a, b)[s - a : e - a]


def _rank(rm, c, L, cfg, exclude=()):
    r = rm.get((c, bucket(L)), {})
    return [
        n
        for n in sorted(r, key=r.get)
        if n not in exclude and not (n == "quad" and L + 2 * cfg["pad"] > cfg["quad_max"])
    ]


def masked_residuals(X, ok, bh, fill_fn, ml_pred, cands, names, rm, cfg):
    """cands: list of (c, s, e); names: predictor per candidate (None = skip) -> list of (pred over [s, e), name) / None"""
    T, C = X.shape
    pad = int(cfg["pad"])
    out = [None] * len(cands)
    vae = []
    for i, ((c, s, e), n) in enumerate(zip(cands, names)):
        if n is None:
            continue
        if n == "vae":
            vae.append(i)
            continue
        out[i] = (_pred_one(X, ok, ml_pred, c, s, e, n, pad), n)
    if vae:  # layers of non-overlapping padded holes, one forward each
        left = sorted(vae, key=lambda i: (cands[i][0], cands[i][1]))
        nl = 0
        while left and nl < int(cfg["max_layers"]):
            cur, rest, end = [], [], {}
            for i in left:
                c, s, e = cands[i]
                if s - pad >= end.get(c, -(10**9)) + 8:
                    cur.append(i)
                    end[c] = e + pad
                else:
                    rest.append(i)
            hid = bh.copy()
            for i in cur:
                c, s, e = cands[i]
                hid[max(0, s - pad) : min(T, e + pad), c] = True
            g = fill_fn(X, hid)
            for i in cur:
                c, s, e = cands[i]
                out[i] = (np.asarray(g[s:e, c], float), "vae")
            left = rest
            nl += 1
        for i in left:  # beyond the layer budget: the best non-VAE predictor
            c, s, e = cands[i]
            alt = _rank(rm, c, e - s, cfg, exclude=("vae",) + (("ml",) if ml_pred is None else ()))
            if alt:
                out[i] = (_pred_one(X, ok, ml_pred, c, s, e, alt[0], pad), alt[0])
    return out


# --------------------------------------------------------------------------------------------------- scores
def scores(x, p, o, sig, m):
    """masked residual e = x - p on observed cells o -> dict of scores / fits (scaled units)"""
    L = x.size
    e = x - p
    w = o & np.isfinite(e)
    n = int(w.sum())
    if n < max(8, L // 2):
        return None
    t = np.arange(1, L + 1, dtype=float)
    tw = t[w]
    ew = e[w]
    trw = (L + 1 - t)[w]
    b = float(ew @ tw / (tw @ tw))
    zf = float(ew @ tw / np.sqrt(tw @ tw) / sig)
    br = float(ew @ trw / (trw @ trw))
    zr = float(ew @ trw / np.sqrt(trw @ trw) / sig)
    sse_r = float(np.sum((ew - b * tw) ** 2))
    sst = float(np.sum((ew - ew.mean()) ** 2)) + 1e-12
    r2 = 1 - sse_r / sst if sst > 1e-9 else 0.0
    r2_0 = 1 - sse_r / (float(ew @ ew) + 1e-12)  # vs. the zero model (start-anchored, baseline 0)
    k = max(5, L // 8)
    ys = np.convolve(np.where(w, e, 0.0), np.ones(k), "same") / np.maximum(
        np.convolve(w.astype(float), np.ones(k), "same"), 1
    )
    agree = float(np.mean(np.sign(ys[w]) == np.sign(b)))
    sse_rr = float(np.sum((ew - br * trw) ** 2))
    r2r = 1 - sse_rr / sst if sst > 1e-9 else 0.0
    agree_r = float(np.mean(np.sign(ys[w]) == np.sign(br)))
    mu = float(np.median(ew))
    zo = float(ew.mean() * np.sqrt(n) / sig)
    sse_l = float(np.sum((ew - mu) ** 2))
    u = (p - m)[w]
    v = (x - m)[w]
    uu = float(u @ u)
    if uu > 1e-9:
        g = float(u @ v / uu)
        for _ in range(3):  # Huber IRLS on the residual v - g u
            rr = v - g * u
            s_ = 1.4826 * np.median(np.abs(rr)) + 1e-9
            wt = np.minimum(1.0, 1.345 * s_ / np.maximum(np.abs(rr), 1e-12))
            den = float(np.sum(wt * u * u))
            g = float(np.sum(wt * u * v) / den) if den > 1e-12 else g
        zg = float((g - 1.0) * np.sqrt(uu) / sig)
        sse_g = float(np.sum((v - g * u) ** 2))
    else:
        g, zg, sse_g = 1.0, 0.0, np.inf
    zc = float(np.sqrt(np.mean(ew * ew)) / sig)
    return dict(
        n=n,
        zc=zc,
        b=b,
        zf=zf,
        zr=zr,
        br=br,
        r2r=r2r,
        agree_r=agree_r,
        r2=r2,
        r2_0=r2_0,
        agree=agree,
        mu=mu,
        zo=zo,
        g=g,
        zg=zg,
        sse=dict(drift=sse_r, offset=sse_l, gain=sse_g),
        e0=float(ew @ ew),
    )


def tail_threshold(s, p_star, qlo, qhi):
    """exponential tail fitted on the qlo..qhi quantiles of |s|, extrapolated to survival p_star"""
    s = np.abs(np.asarray(s, float))
    s = s[np.isfinite(s)]
    if s.size < 20:
        return np.inf
    qs = np.linspace(qlo, qhi, 9)
    v = np.quantile(s, qs)
    if v[-1] - v[0] <= 1e-9:
        return float(v[-1]) * 10 + 1e-6
    A = np.stack([np.ones_like(v), v], 1)
    y = np.log(1 - qs)
    (a0, a1), *_ = np.linalg.lstsq(A, y, rcond=None)
    if a1 >= 0:
        return np.inf
    th = (np.log(p_star) - a0) / a1
    return float(max(th, v[-1]))


# --------------------------------------------------------------------------------------------------- detection
def detect(ctx, X, ok, bh, g_blk, fill_fn, art, cfg, q1, rel, tr, sc_raw):
    from .s4_drift import candidates as _cands

    T, C = X.shape
    types = tuple(cfg["q1_types"] if q1 else cfg["types"])
    ml_pred = None
    if art and os.path.exists(os.path.join(art, "mc_ml.npz")):
        try:
            with np.load(os.path.join(art, "mc_ml.npz")) as z:
                r = np.asarray(z["res"], float) / np.asarray(ctx.q, float)[None, :]
            if r.shape == X.shape:
                ml_pred = np.where(np.isfinite(r), X - r, np.nan)
        except Exception:
            ml_pred = None
    info = {}
    NE = _natural(ctx, art) if cfg["guard"] in ("both", "natural") else None
    disc = np.array([is_discrete(np.asarray(ctx.X_raw[:, c], float), ok[:, c]) for c in range(C)])
    skip = disc.copy() if (NE is None or cfg["guard"] == "both") else np.zeros(C, bool)
    if NE is not None:
        try:
            NE.get_model(ctx, art=art)  # A's model cached on ctx (reads <art>/mc_std, mc_ml, state_r2s)
        except Exception as ex:
            info["nat_err"] = repr(ex)[:200]
            NE = None
            skip = disc.copy()
    info.update(
        types=list(types),
        ml=ml_pred is not None,
        natural=NE is not None,
        discrete=np.flatnonzero(disc).tolist(),
    )
    minL = (
        min(int(cfg["minL"]), int(cfg["minL_lvl"]))
        if any(t != "drift" for t in types)
        else int(cfg["minL"])
    )
    ccfg = dict(
        bs=int(cfg["bs"]), pen=float(cfg["pen"]), maxmerge=int(cfg["maxmerge"]), minL=minL, bref=False
    )
    rg = np.where(ok, X - np.asarray(g_blk, float), np.nan)
    cands = []
    for c in range(C):
        if skip[c]:
            continue
        S = set()
        for src in ("gblk", "ml") if cfg["cand"] == "both" else (cfg["cand"],):
            r = rg[:, c] if src == "gblk" or ml_pred is None else (X[:, c] - ml_pred[:, c])
            okc = ok[:, c] & np.isfinite(r)
            if okc.sum() < 64:
                continue
            S |= set(_cands(np.where(okc, r, 0.0), okc, ccfg))
        cands += [
            (c, int(s), int(e))
            for s, e in sorted(S)
            if e - s <= min(cfg["max_frac"] * T, cfg["maxL"] or np.inf)
        ]
    info["n_cand"] = len(cands)
    if not cands:
        return [], info
    best, rm = choose_preds(X, ok, tr, fill_fn, bh, ml_pred, rel, cfg)
    info["best"] = {f"{c}:{b}": n for (c, b), n in sorted(best.items()) if not skip[c]}
    avail = tuple(
        n for n in ("vae", "ml") if (n == "vae" and fill_fn is None) or (n == "ml" and ml_pred is None)
    )
    names = [(_rank(rm, c, e - s, cfg, exclude=avail) or [None])[0] for c, s, e in cands]
    P = masked_residuals(X, ok, bh, fill_fn, ml_pred, cands, names, rm, cfg)
    med = np.array([np.median(X[ok[:, c], c]) if ok[:, c].any() else 0.0 for c in range(C)])
    rows = []
    for (c, s, e), pp in zip(cands, P):
        if pp is None:
            continue
        sig = rm.get((c, bucket(e - s)), {}).get(pp[1])
        if not sig or not np.isfinite(sig) or sig <= 0:
            continue
        d = scores(X[s:e, c], pp[0], ok[s:e, c], sig, med[c])
        if d is None:
            continue
        d.update(c=c, s=s, e=e, pred=pp[1], sig=sig, _p=np.asarray(pp[0], float))
        k = max(4, min(16, (e - s) // 4))
        a_ = X[e - k : e, c][ok[e - k : e, c]]
        b_ = X[e : e + k, c][ok[e : e + k, c]]
        K = 16
        pd_ = int(cfg["pad"])
        l_ = X[max(0, s - pd_ - K) : max(0, s - pd_), c][ok[max(0, s - pd_ - K) : max(0, s - pd_), c]]
        r_ = X[e + pd_ : e + pd_ + K, c][ok[e + pd_ : e + pd_ + K, c]]
        d["bal"] = (
            float(abs(np.median(r_) - np.median(l_)) / abs(d["b"] * (e - s)))
            if (l_.size >= 4 and r_.size >= 4 and d["b"] != 0)
            else np.inf
        )
        d["bal_r"] = (
            float(abs(np.median(r_) - np.median(l_)) / abs(d["br"] * (e - s)))
            if (l_.size >= 4 and r_.size >= 4 and d["br"] != 0)
            else np.inf
        )
        d["ret"] = (
            float((np.median(a_) - np.median(b_)) / (d["b"] * (e - s)))
            if (a_.size >= 3 and b_.size >= 3 and d["b"] != 0)
            else np.nan
        )
        rows.append(d)
    info["n_scored"] = len(rows)
    key = dict(drift="zf", offset="zo", gain="zg", ctx="zc")
    th = {}
    for ty in types:
        n_tests = sum(
            1
            for d in rows
            if (e_ := d["e"] - d["s"]) >= (cfg["minL"] if ty == "drift" else cfg["minL_lvl"])
        )
        if n_tests == 0:
            continue
        if cfg["ntest"] == "seg":  # effective tests: the distinct PELT segments (unions share cells)
            n_tests = max(1.0, n_tests / (1 + int(cfg["maxmerge"])) * 2)
        p_star = float(cfg["fpc"]) / n_tests
        for c in range(C):
            v = [
                d
                for d in rows
                if d["c"] == c and d["e"] - d["s"] >= (cfg["minL"] if ty == "drift" else cfg["minL_lvl"])
            ]
            if not v:
                continue
            t1 = tail_threshold([d[key[ty]] for d in v], p_star, cfg["qlo"], cfg["qhi"])
            if ty == "drift" and cfg["rev"]:
                t1 = max(t1, tail_threshold([d["zr"] for d in v], p_star, cfg["qlo"], cfg["qhi"]))
            if (
                ty == "drift" and cfg["mirror"]
            ):  # time-reversed null of the whole drift rule: the largest end-anchored
                m_ = [
                    abs(d["zr"])
                    for d in v
                    if d["r2r"] >= cfg["r2_min"]
                    and d["agree_r"] >= cfg["sign_min"]  # (reversed
                    and d.get("bal_r", np.inf) <= (cfg["bal"] or np.inf)
                ]  # start-anchored)
                t1 = max(t1, cfg["mirror"] * max(m_, default=0.0))  # shape score
            th[(ty, c)] = t1
    info["theta"] = {f"{t}:{c}": round(v, 2) for (t, c), v in th.items()}
    hits = []
    for d in rows:
        L = d["e"] - d["s"]
        sse = {
            t: d["sse"][t]
            for t in types
            if t != "ctx" and L >= (cfg["minL"] if t == "drift" else cfg["minL_lvl"])
        }
        if not sse and "ctx" not in types:
            continue
        ty = min(sse, key=sse.get) if sse else None  # BIC with one parameter each = smallest SSE
        if (
            "ctx" in types
            and L >= cfg["minL_lvl"]
            and L <= cfg["ctx_maxL"]
            and (ty is None or 1 - sse[ty] / max(d["e0"], 1e-12) < cfg["ctx_expl"])
        ):
            ty = "ctx"  # no one-parameter type explains the masked residual: CTX
        t1 = th.get((ty, d["c"]), np.inf)
        z = abs(d[key[ty]])
        if not np.isfinite(t1) or z < t1:
            continue
        if ty == "drift" and not (d["r2"] >= cfg["r2_min"] and d["agree"] >= cfg["sign_min"]):
            continue
        if (
            ty == "drift"
            and cfg["ret_min"]
            and not (np.isfinite(d["ret"]) and cfg["ret_min"] <= d["ret"] <= 1.0 / cfg["ret_min"])
        ):
            continue  # the ramp ends with the return step (start-anchored ramp shape)
        if ty == "drift" and cfg["bal"] and not (d["bal"] <= cfg["bal"]):
            continue  # flank balance: the series returns to the pre-segment baseline
        if ty == "gain" and not (cfg["gain_lo"] <= d["g"] <= cfg["gain_hi"]):
            continue
        hits.append((z / t1, ty, d))
    if cfg["confirm"] and hits:  # second view: the next-best predictor of another kind must show the
        cc = []
        nm2 = []  # same correction (same sign, amplitude ratio in [confirm, 1/confirm])
        for r_, ty, d in hits:
            alt = _rank(
                rm,
                d["c"],
                d["e"] - d["s"],
                cfg,
                exclude=avail + (d["pred"],) + (("quad",) if d["pred"] in ("lin", "quad") else ()),
            )
            cc.append((d["c"], d["s"], d["e"]))
            nm2.append(alt[0] if alt else None)
        P2 = masked_residuals(X, ok, bh, fill_fn, ml_pred, cc, nm2, rm, cfg)
        kept = []
        for (r_, ty, d), pp in zip(hits, P2):
            if pp is None:
                d["conf"] = None
                kept.append((r_, ty, d))
                continue
            d2 = scores(X[d["s"] : d["e"], d["c"]], pp[0], ok[d["s"] : d["e"], d["c"]], 1.0, med[d["c"]])
            v1, v2 = (
                {"drift": d["b"], "offset": d["mu"], "gain": d["g"] - 1.0}[ty],
                (
                    None
                    if d2 is None
                    else {"drift": d2["b"], "offset": d2["mu"], "gain": d2["g"] - 1.0}[ty]
                ),
            )
            ratio = (v2 / v1) if (v2 is not None and v1 != 0) else 0.0
            d["conf"] = (pp[1], round(float(ratio), 3))
            if cfg["confirm"] <= ratio <= (cfg["confirm_hi"] or 1.0 / cfg["confirm"]):
                kept.append((r_, ty, d))
        info["n_unconfirmed"] = len(hits) - len(kept)
        hits = kept
    if (
        hits and cfg["stuck_run"]
    ):  # a frozen run on a trending signal makes the same masked-residual ramp
        Xr_ = np.asarray(ctx.X_raw, float)
        kept = []  # as a drift, but a drift changes the value every cell: a segment with
        for r_, ty, d in hits:  # an exact-repeat run >= stuck_run observed cells is not a drift
            x_ = Xr_[d["s"] : d["e"], d["c"]]
            z_ = np.r_[False, (np.diff(x_) == 0) & np.isfinite(x_[1:]) & np.isfinite(x_[:-1]), False]
            st_ = np.flatnonzero(z_[1:] & ~z_[:-1])
            en_ = np.flatnonzero(~z_[1:] & z_[:-1])
            d["run"] = int((en_ - st_).max()) + 1 if st_.size else 1
            if d["run"] < cfg["stuck_run"]:
                kept.append((r_, ty, d))
        info["n_stuck_rejected"] = len(hits) - len(kept)
        hits = kept
    if (
        hits and cfg["ml_min"] is not None and cfg["third"] == "ml_flank" and ml_pred is not None
    ):  # third view (S4): the M-L
        kept = []  # channel-out residual (x_c never enters its prediction) must keep
        for r_, ty, d in hits:  # >= ml_min of the ramp (flank baseline); a natural event is predicted
            c, s, e = d["c"], d["s"], d["e"]
            rr = X[:, c] - ml_pred[:, c]  # from the other channels
            fl = np.r_[rr[max(0, s - 32) : s], rr[e : e + 32]]
            fl = fl[np.isfinite(fl)]
            em = rr[s:e] - (np.median(fl) if fl.size else 0.0)
            w = np.isfinite(em) & ok[s:e, c]
            t = np.arange(1, e - s + 1, dtype=float)
            v_ml = (
                (float(em[w] @ t[w] / (t[w] @ t[w])) if ty == "drift" else float(np.mean(em[w])))
                if w.sum() >= 8
                else np.nan
            )
            v1 = d["b"] if ty == "drift" else d["mu"]
            d["ml_ratio"] = ("ml", round(v_ml / v1, 3)) if (np.isfinite(v_ml) and v1 != 0) else None
            if d["ml_ratio"] is None or d["ml_ratio"][1] >= cfg["ml_min"]:
                kept.append((r_, ty, d))
        info["n_ml_rejected"] = len(hits) - len(kept)
        hits = kept
    elif (
        hits and cfg["ml_min"] is not None and cfg["third"] == "any"
    ):  # third view: the remaining predictor kind (VAE / M-L / linear, not used by
        fam_ = lambda n: (
            "lin" if n in ("lin", "quad") else n
        )  # the first two) must keep >= ml_min of the correction
        cc, nm3 = [], []
        for r_, ty, d in hits:
            used_ = {fam_(d["pred"]), fam_((d.get("conf") or (None,))[0] or "")}
            third = [
                n
                for n in ("vae", "ml", "lin")
                if n not in used_
                and n not in avail
                and n in rm.get((d["c"], bucket(d["e"] - d["s"])), {})
            ]
            cc.append((d["c"], d["s"], d["e"]))
            nm3.append(third[0] if third else None)
        P3 = masked_residuals(X, ok, bh, fill_fn, ml_pred, cc, nm3, rm, cfg)
        kept = []
        for (r_, ty, d), pp in zip(hits, P3):
            d3 = (
                None
                if pp is None
                else scores(
                    X[d["s"] : d["e"], d["c"]], pp[0], ok[d["s"] : d["e"], d["c"]], 1.0, med[d["c"]]
                )
            )
            v1 = {"drift": d["b"], "offset": d["mu"], "gain": d["g"] - 1.0, "ctx": d["zc"]}[ty]
            v3 = (
                None
                if d3 is None
                else {
                    "drift": d3["b"],
                    "offset": d3["mu"],
                    "gain": d3["g"] - 1.0,
                    "ctx": d3["zc"] * d["sig"],
                }[ty]
            )
            d["ml_ratio"] = (pp[1], round(float(v3 / v1), 3)) if (v3 is not None and v1 != 0) else None
            if d["ml_ratio"] is None or d["ml_ratio"][1] >= cfg["ml_min"]:
                kept.append((r_, ty, d))
        info["n_ml_rejected"] = len(hits) - len(kept)
        hits = kept
    if hits and cfg["sync_max"]:  # system-level event: >= sync_max other channels show a scored
        thr = {
            c: th.get(("drift", c), np.inf) for c in range(C)
        }  # same-shape candidate (|z| >= theta / 2) over the segment
        sp = [
            d
            for d in rows
            if d["r2"] >= cfg["r2_min"]
            and d["agree"] >= cfg["sign_min"]
            and abs(d["zf"]) >= 0.5 * thr[d["c"]]
        ]
        kept = []
        for r_, ty, d in hits:
            L = d["e"] - d["s"]
            oth = {
                o["c"]
                for o in sp
                if o["c"] != d["c"] and min(o["e"], d["e"]) - max(o["s"], d["s"]) >= 0.5 * L
            }
            d["sync"] = len(oth)
            if len(oth) < cfg["sync_max"]:
                kept.append((r_, ty, d))
        info["n_sync_rejected"] = len(hits) - len(kept)
        hits = kept
    hits.sort(key=lambda h: -h[0])
    sel, used = [], {}
    for r_, ty, d in hits:
        c, s, e = d["c"], d["s"], d["e"]
        if any(not (e <= a or s >= b) for a, b in used.get(c, [])):
            continue
        if NE is not None:  # A's guard: discrete / stair channel and natural >= theta -> not written
            try:
                g_ = bool(
                    NE.guard(
                        ctx,
                        [dict(c=c, s=s, e=e)],
                        float(cfg["nat_max"]),
                        g=float(cfg["nat_g"]),
                        kinds=("discrete", "stair"),
                    )[0]
                )
            except Exception:
                g_ = bool(disc[c])
            d["nat"] = g_
            if g_:
                continue
            if (
                cfg["expl_max"] is not None
            ):  # A's system-level check: the end step of the segment is explained by
                try:  # the other channels (cross-channel subspace) -> natural event
                    ex = NE.row_coherence(ctx, e, e + 64, ch=c).get("explain")
                except Exception:
                    ex = None
                d["expl"] = None if ex is None else round(float(ex), 2)
                if ex is not None and ex >= cfg["expl_max"]:
                    continue
        used.setdefault(c, []).append((s, e))
        sel.append((ty, d))
    info["n_hits"] = len(hits)
    if cfg.get("dump") and art:  # diagnostics: every scored candidate (no effect on the output)
        ks = (
            "c",
            "s",
            "e",
            "zf",
            "zr",
            "zo",
            "zg",
            "r2",
            "agree",
            "b",
            "mu",
            "g",
            "sig",
            "n",
            "ret",
            "bal",
            "r2r",
            "agree_r",
        )
        np.savez_compressed(
            os.path.join(art, "scale_detect_rows.npz"),
            **{k: np.array([d[k] for d in rows], float) for k in ks},
            pred=np.array([d["pred"] for d in rows]),
            th=np.array(
                [[th.get((t, c), np.nan) for t in ("drift", "offset", "gain")] for c in range(C)]
            ),
        )
    return sel, info


# --------------------------------------------------------------------------------------------------- engine hook
def run_engine(spec, ctx, Y, flags, M0, g_blk, fill_fn, art, judges_path, segs, acc, rws, q1):

    import time as _time
    from .selfcheck_common import trusted_mask, scales

    t0 = _time.time()
    cfg = dict(DEF)
    cfg.update(spec if isinstance(spec, dict) else {})
    if (
        not q1 and not cfg["fwide"]
    ):  # deployed as the q1 directed operator only (fwide = screening option)
        return Y, flags, dict(used=False, why="fwide call", seconds=0.0)
    X, Xr = np.asarray(ctx.X, float), np.asarray(ctx.X_raw, float)
    T, C = X.shape
    obs = np.asarray(ctx.obs, bool)
    M0 = np.asarray(M0, bool)
    q, medr = np.asarray(ctx.q, float), np.asarray(ctx.med, float)
    if art and os.path.exists(os.path.join(art, "v6_judges.npz")):
        judges_path = os.path.join(art, "v6_judges.npz")
    lj3 = None
    if judges_path and os.path.exists(judges_path):
        with np.load(judges_path) as z:
            lj3 = z["lfdr_J3"] if "lfdr_J3" in z.files else None
    accm = np.zeros((T, C), bool)
    local = np.zeros((T, C), bool)
    for sg, a in zip(segs, acc):
        if a:
            accm[sg.s : sg.e, sg.c] = True
            if sg.type in ("spike", "stuck", "noise", "shift"):
                local[sg.s : sg.e, sg.c] = True
    if rws is not None:
        for a_, b_ in zip(rws[0].tolist(), rws[1].tolist()):
            accm[a_:b_, :] = True
    tr = trusted_mask(Xr, ctx.pi, accm, lj3, M0) & obs
    sc_raw = scales(Xr, tr)[0]
    ok = obs & ~M0 & np.isfinite(X)
    bh = M0 | ~obs
    rel = str(getattr(ctx, "run_id", ""))
    sel, info = detect(ctx, X, ok, bh, g_blk, fill_fn, art, cfg, q1, rel, tr, sc_raw)
    Y = np.array(Y, copy=True)
    ch = np.zeros((T, C), bool)
    out = []
    for ty, d in sel:
        c, s, e = d["c"], d["s"], d["e"]
        L = e - s
        t = np.arange(1, L + 1, dtype=float)
        o = obs[s:e, c] & np.isfinite(Xr[s:e, c])
        cov = float(accm[s:e, c].mean())
        chg = float(
            (
                obs[s:e, c] & np.asarray(flags, bool)[s:e, c] & (np.asarray(Y)[s:e, c] != Xr[s:e, c])
            ).mean()
        )
        if (
            cfg["flag_max"] is not None and chg > cfg["flag_max"]
        ):  # another operator (engine / S6) already repaired part of it:
            out.append(dict(c=int(c), s=int(s), e=int(e), type=ty, chg=round(chg, 2), written=False))
            continue  # not stacked
        if (
            not q1 and cov >= cfg["cov_max"]
        ):  # fwide: the engine already accepted most of it -> its pullback stays
            out.append(dict(c=int(c), s=int(s), e=int(e), type=ty, cov=round(cov, 2), written=False))
            continue
        if (
            ty == "ctx"
            or (ty == "drift" and cfg["wb"] == "pred")
            or (ty != "drift" and cfg["wb_lvl"] == "pred")
        ):
            v = medr[c] + q[c] * d["_p"]  # the masked (self-check selected) prediction
            corr = Xr[s:e, c] - v
        elif ty == "drift":
            corr = q[c] * d["b"] * t
            v = Xr[s:e, c] - corr
        elif ty == "offset":
            if (
                cfg["offset_fix"] == "edge"
            ):  # edge-anchored: median of e on the first / last k observed cells
                k = int(cfg["k_edge"])
                w = ok[s:e, c] & np.isfinite(d["_p"])
                ii = np.flatnonzero(w)
                idx = np.r_[ii[:k], ii[-k:]] if ii.size else ii
                delta = float(np.median(X[s:e, c][idx] - d["_p"][idx])) if idx.size else d["mu"]
            else:
                delta = d["mu"]
            corr = np.full(L, q[c] * delta)
            v = Xr[s:e, c] - corr
        else:  # gain: x <- m + (x - m) / g (m = channel median)
            m_raw = medr[c] + q[c] * float(np.median(X[ok[:, c], c]))
            v = m_raw + (Xr[s:e, c] - m_raw) / d["g"]
            corr = Xr[s:e, c] - v
        o = o & np.isfinite(v)
        mc = float(np.mean(np.abs(corr[o]))) if o.any() else 0.0
        rec = dict(
            c=int(c),
            s=int(s),
            e=int(e),
            type=ty,
            z=round(float(d[dict(drift="zf", offset="zo", gain="zg", ctx="zc")[ty]]), 2),
            cov=round(cov, 2),
            pred=d["pred"],
            conf=d.get("conf"),
            expl=d.get("expl"),
            ml_ratio=d.get("ml_ratio"),
            sync=d.get("sync"),
            ret=round(float(d.get("ret", np.nan)), 2),
            bal=round(float(d.get("bal", np.nan)), 2),
            mean_corr_sc=round(mc / max(sc_raw[c], 1e-12), 3),
            nat=d.get("nat"),
        )
        if mc < cfg["sub"] * sc_raw[c]:  # substantial-change rule
            rec["written"] = False
            out.append(rec)
            continue
        wmask = o & ~local[s:e, c]  # engine's local corrections (spike / stuck / noise / shift) kept
        if cfg["keep_flagged"]:  # every cell the engine already changed / filled (M) keeps its value
            wmask &= ~np.asarray(flags, bool)[s:e, c] & ~M0[s:e, c]
        Y[s:e, c] = np.where(wmask, v, Y[s:e, c])
        ch[s:e, c] |= wmask
        if cfg["fill_miss"]:  # missing cells inside: the masked (scale-matched) prediction
            mm = ~obs[s:e, c] & np.isfinite(d["_p"])
            Y[s:e, c] = np.where(mm, medr[c] + q[c] * d["_p"], Y[s:e, c])
        rec["written"] = True
        out.append(rec)
    flags = np.asarray(flags, bool) | ch
    info.update(
        segs=out,
        n_written=int(sum(1 for r in out if r.get("written"))),
        changed_frac=float(ch[obs].mean()) if obs.any() else 0.0,
        seconds=round(_time.time() - t0, 1),
        judges=lj3 is not None,
        q1=bool(q1),
    )
    return Y, flags, info
