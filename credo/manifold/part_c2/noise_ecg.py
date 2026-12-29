import json, os

import numpy as np

ECG_DEFAULTS = dict(
    q_frac=0.2,
    k_max=3,
    th_hi=0.6,
    th_lo=0.3,
    cap=0.8,
    lam_min=0.2,
    r_max=12,
    baseline=False,
    pre=0.3,
    post=0.55,
    passes=2,
    wiener=True,
    min_class=20,
    rho_class=0.85,
    capB=0.8,
    requiet=False,
    q_hi=0.95,
    sub=0.2,
)


def _cfg(p):
    c = dict(ECG_DEFAULTS)
    c.update(p if isinstance(p, dict) else {})
    return c


def _fill_nan(X):
    X = np.array(X, np.float64, copy=True)
    t = np.arange(X.shape[0])
    for c in range(X.shape[1]):
        m = np.isfinite(X[:, c])
        if m.all() or not m.any():
            X[~m, c] = 0.0 if not m.any() else X[~m, c]
            continue
        X[~m, c] = np.interp(t[~m], t[m], X[m, c])
    return X


def _deriv_energy(X):
    D = np.zeros_like(X)
    D[1:-1] = (X[2:] - X[:-2]) / 2.0
    s = np.median(np.abs(D), 0) + 1e-12
    return ((D / s) ** 2).sum(1)


def _period(d, lo=30, hi=3000):
    from scipy.ndimage import uniform_filter1d

    y = uniform_filter1d(d, 5)
    y = np.minimum(y, np.quantile(y, 0.999))
    y = y - y.mean()
    n = 1 << int(np.ceil(np.log2(2 * y.size)))
    f = np.fft.rfft(y, n)
    a = np.fft.irfft(f * np.conj(f), n)[: hi + 1]
    a = a / max(a[0], 1e-300)
    hi = min(hi, a.size - 1)
    P = lo + int(np.argmax(a[lo:hi]))
    for m in (3, 2):  # a strong sub-multiple = the beat period (bigeminy, harmonics)
        q = int(round(P / m))
        if q >= lo:
            w = a[max(lo, q - 3) : q + 4]
            if w.size and w.max() >= 0.7 * a[P]:
                P = max(lo, q - 3) + int(np.argmax(w))
                break
    return int(P), float(a[P])


def _win_stat(X, W):
    """(m,) quietness statistic of non-overlapping W windows: sum over leads of ln median of the squared point residual"""
    R = np.zeros_like(X)
    R[1:-1] = X[1:-1] - (X[:-2] + X[2:]) / 2.0
    m = X.shape[0] // W
    st = np.zeros(m)
    for c in range(X.shape[1]):
        r2 = (R[: m * W, c] ** 2).reshape(m, W)
        st += np.log(np.median(r2, 1) + 1e-300)
    return st


def _peaks(s, sep, th):
    """greedy peaks of s (descending) >= th with min separation sep"""
    from scipy.ndimage import maximum_filter1d

    loc = np.flatnonzero((s >= th) & (s == maximum_filter1d(s, max(3, int(sep) | 1))))
    order = loc[np.argsort(-s[loc])]
    taken = np.zeros(s.size, bool)
    out = []
    for i in order:
        a, b = max(0, i - int(sep)), min(s.size, i + int(sep) + 1)
        if taken[a:b].any():
            continue
        taken[i] = True
        out.append(i)
    return np.sort(np.array(out, np.int64))


def _windows(X, idx, a, b):
    """(n, (a+b)*C) beat windows (leads concatenated) of the fiducials idx (all inside)"""
    T, C = X.shape
    k = np.arange(-a, b)
    M = X[idx[:, None] + k[None, :], :]  # (n, L, C)
    return M.transpose(0, 2, 1).reshape(len(idx), -1)


def _nuis(L, C):
    """(L*C, 2C) orthonormal nuisance basis: per-lead offset and slope"""
    t = np.linspace(-1, 1, L)
    N = np.zeros((L * C, 2 * C))
    for c in range(C):
        N[c * L : (c + 1) * L, 2 * c] = 1.0
        N[c * L : (c + 1) * L, 2 * c + 1] = t
    q, _ = np.linalg.qr(N)
    return q


def _ncc(Z, tmpl, L):
    """normalised cross-correlation (summed over leads) of every window start t with the (L, C) template; length T-L+1"""
    from scipy.signal import fftconvolve

    T, C = Z.shape
    num = np.zeros(T - L + 1)
    en = np.zeros(T - L + 1)
    tn = 0.0
    for c in range(C):
        tc = tmpl[:, c] - tmpl[:, c].mean()
        tn += float(tc @ tc)
        num += fftconvolve(Z[:, c], tc[::-1], mode="valid")
        cs = np.concatenate([[0.0], np.cumsum(Z[:, c])])
        cs2 = np.concatenate([[0.0], np.cumsum(Z[:, c] ** 2)])
        s1 = cs[L:] - cs[:-L]
        s2 = cs2[L:] - cs2[:-L]
        en += np.maximum(s2 - s1 * s1 / L, 0.0)
    return num / np.sqrt(np.maximum(tn * en, 1e-300))


def _align(Z, idx, tmpl, a, b, sh):
    """shift each fiducial by the lag (|lag| <= sh) maximising the cross-correlation with tmpl (L, C)"""
    T = Z.shape[0]
    out = idx.copy()
    tf = (tmpl - tmpl.mean(0)).T.reshape(-1)
    for i, t in enumerate(idx):
        best, bl = -np.inf, 0
        for l in range(-sh, sh + 1):
            u = t + l
            if u - a < 0 or u + b > T:
                continue
            w = Z[u - a : u + b, :].T.reshape(-1)
            v = float(tf @ (w - np.repeat(Z[u - a : u + b, :].mean(0), a + b)))
            if v > best:
                best, bl = v, l
        out[i] = t + bl
    return out


def _cluster(Yq, kmax, rho, nmin):
    """greedy correlation clustering of the (n, D) quiet beats (nuisance-free); returns templates (k, D), labels (n,)"""

    def corr(A, t):
        A0 = A - A.mean(1, keepdims=True)
        t0 = t - t.mean()
        return (A0 @ t0) / np.sqrt(np.maximum((A0 * A0).sum(1) * float(t0 @ t0), 1e-300))

    T_ = [np.median(Yq, 0)]
    for _ in range(kmax - 1):
        R = np.max(np.stack([corr(Yq, t) for t in T_], 1), 1)
        rest = R < rho
        if rest.sum() < nmin:
            break
        T_.append(np.median(Yq[rest], 0))
    for _ in range(3):  # reassign / recompute
        lab = np.argmax(np.stack([corr(Yq, t) for t in T_], 1), 1)
        keep = [k for k in range(len(T_)) if (lab == k).sum() >= nmin]
        if not keep:
            keep = [int(np.bincount(lab).argmax())]
        T_ = [np.median(Yq[lab == k], 0) for k in keep]
    lab = np.argmax(np.stack([corr(Yq, t) for t in T_], 1), 1)
    return np.stack(T_), lab


def _rank_by_holes(Yc, rmax, L, C, rng):
    """rank of the class subspace by holes: 2 folds over the quiet beats; per held-out beat one lead's contiguous quarter
    hidden and predicted (least squares on the visible coordinates, mu + U b); returns (r, held-out full-projection residual
    variance per coordinate at r)"""
    n = Yc.shape[0]
    rmax = int(max(0, min(rmax, n // 4 - 1)))
    perm = rng.permutation(n)
    folds = [perm[: n // 2], perm[n // 2 :]]
    D = Yc.shape[1]
    hl = max(4, L // 4)
    err = np.zeros(rmax + 1)
    res = np.zeros(rmax + 1)
    cnt = 0
    for f in range(2):
        tr, te = folds[1 - f], folds[f]
        mu = Yc[tr].mean(0)
        U = np.linalg.svd(Yc[tr] - mu, full_matrices=False)[2][:rmax].T if rmax > 0 else np.zeros((D, 0))
        for j in te:
            c = rng.integers(C)
            s = c * L + rng.integers(0, L - hl)
            hid = np.zeros(D, bool)
            hid[s : s + hl] = True
            y = Yc[j] - mu
            for r in range(rmax + 1):
                Ur = U[:, :r]
                if r:
                    bv = np.linalg.lstsq(Ur[~hid], y[~hid], rcond=None)[0]
                    pr = Ur @ bv
                    bf = Ur.T @ y
                    full = y - Ur @ bf
                else:
                    pr = np.zeros(D)
                    full = y
                err[r] += float(np.mean((y[hid] - pr[hid]) ** 2))
                res[r] += float(np.mean(full**2))
            cnt += 1
    err /= max(cnt, 1)
    res /= max(cnt, 1)
    r = int(np.argmin(err))
    return r, float(res[r]) * D / max(D - r, 1), err.tolist()


def _detect(Z, X, quiet, ds, P, a, b, cfg, rng, N):
    """templates (quiet beats), classes, subspaces, matched-filter detection with the RR prior"""
    T, C = X.shape
    L = a + b
    dq = np.where(quiet, ds, 0.0)
    th0 = 0.3 * np.quantile(ds[quiet], 0.995)
    fid = _peaks(dq, 0.5 * P, th0)
    fid = fid[(fid - a - 4 >= 0) & (fid + b + 4 <= T)]
    if fid.size < 30:
        return None
    W0 = Z[fid[:, None] + np.arange(-a, b)[None, :], :]
    tm = np.median(W0 - W0.mean(1, keepdims=True), 0)
    for _ in range(2):
        fid = _align(Z, fid, tm, a, b, max(2, P // 20))
        fid = fid[(fid - a >= 0) & (fid + b <= T)]
        Wb = Z[fid[:, None] + np.arange(-a, b)[None, :], :]
        tm = np.median(Wb - Wb.mean(1, keepdims=True), 0)
    Yq = _windows(X, fid, a, b)
    Yq = Yq - (Yq @ N) @ N.T  # nuisance complement
    nmin = max(int(cfg["min_class"]), int(0.02 * len(fid)))
    tmpl, lab = _cluster(Yq, int(cfg["k_max"]), float(cfg["rho_class"]), nmin)
    K = tmpl.shape[0]
    mods = []
    for k in range(K):
        Yc = Yq[lab == k]
        r, sq, errs = _rank_by_holes(Yc, int(cfg["r_max"]), L, C, rng)
        mu = Yc.mean(0)
        sv = np.linalg.svd(Yc - mu, full_matrices=False)
        mods.append(
            dict(
                mu=mu,
                U=sv[2][:r].T,
                ev=(sv[1][:r] ** 2) / max(len(Yc) - 1, 1),
                r=r,
                sq=sq,
                n=int(len(Yc)),
                hole_err=[round(e, 6) for e in errs[:6]],
            )
        )
    S = np.full((K, T), -1.0)
    for k in range(K):
        S[k, a : a + T - L + 1] = _ncc(Z, tmpl[k].reshape(C, L).T, L)
    s = S.max(0)
    cl = S.argmax(0)
    beats = _peaks(s, 0.4 * P, float(cfg["th_hi"]))
    rr = float(np.median(np.diff(beats))) if beats.size > 3 else float(P)
    add = []
    hw = 0.25 * rr
    for i in range(len(beats) - 1):  # gaps > 1.5 RR: RR prior, sequential prediction from the left beat:
        u, v = int(beats[i]), int(
            beats[i + 1]
        )  # best NCC within +-0.25 RR of the predicted position (>= th_lo,
        if v - u <= 1.5 * rr:  # >= 0.6 RR before v); none -> the prediction advances by one RR
            continue
        prev = float(u)
        while prev + rr < v - 0.6 * rr:
            lo, hi = int(prev + rr - hw), int(min(prev + rr + hw, v - 0.6 * rr))
            if hi <= lo:
                break
            j = lo + int(np.argmax(s[lo : hi + 1]))
            if s[j] >= float(cfg["th_lo"]):
                add.append(j)
                prev = float(j)
            else:
                prev = prev + rr
    if add:
        beats = np.sort(np.concatenate([beats, np.array(add, np.int64)]))
    beats = beats[(beats - a >= 0) & (beats + b <= T)]
    return dict(
        beats=beats,
        cl=cl[beats],
        ncc=s[beats],
        mods=mods,
        K=K,
        rr=rr,
        n_quiet_beats=int(len(fid)),
        n_gap_added=len(add),
    )


def _shapes(X, D, a, b, N, cfg):
    """per detected beat: nuisance-free projected shape (mu + U b_w) and the projection residual variance"""
    beats, cb, mods = D["beats"], D["cl"], D["mods"]
    C = X.shape[1]
    L = a + b
    Yb = _windows(X, beats, a, b)
    Yr = Yb - (Yb @ N) @ N.T
    shape = np.zeros((len(beats), L * C))
    vres = np.zeros(len(beats))
    for k, M_ in enumerate(mods):
        ii = np.flatnonzero(cb == k)
        if not ii.size:
            continue
        y = Yr[ii] - M_["mu"]
        bl = y @ M_["U"]
        e = y - bl @ M_["U"].T
        ve = (e**2).mean(1) * (L * C) / max(L * C - M_["r"], 1)
        vres[ii] = ve
        if cfg["wiener"] and M_["r"]:
            sn = np.maximum(ve - M_["sq"], 0.0)[:, None]  # per-coordinate excess (noise) variance
            bl = bl * (M_["ev"][None, :] / (M_["ev"][None, :] + sn))
        shape[ii] = M_["mu"] + bl @ M_["U"].T
    return shape, vres


def beat_manifold(X0, p, seed=0):
    """(T, C) raw -> (X_hat, info).  See the module docstring."""
    from scipy.ndimage import median_filter, uniform_filter1d

    cfg = _cfg(p)
    rng = np.random.default_rng(seed)
    fin = np.isfinite(X0)
    X = _fill_nan(X0)
    T, C = X.shape
    info = dict(T=T, C=C)
    d = _deriv_energy(X)
    P, ac = _period(d)
    info.update(P0=P, acf=round(ac, 3))
    Wq = 4 * P
    m = T // Wq
    if m < 10 or ac < 0.1:
        info["skip"] = "short / not periodic"
        return X0, info
    st = _win_stat(X, Wq)
    qw = st <= np.quantile(st, cfg["q_frac"])
    quiet = np.zeros(T, bool)
    quiet[: m * Wq] = np.repeat(qw, Wq)
    ds = uniform_filter1d(d, 5)
    Pb = P
    for ps in range(int(cfg["passes"])):
        a, b = int(round(cfg["pre"] * Pb)), int(round(cfg["post"] * Pb))
        L = a + b
        N = _nuis(L, C)
        Z = X - uniform_filter1d(X, size=Pb, axis=0, mode="nearest")  # high-passed (matching only)
        D = _detect(Z, X, quiet, ds, Pb, a, b, cfg, rng, N)
        if D is None:
            info["skip"] = f"too few quiet beats (pass {ps})"
            return X0, info
        shape, vres = _shapes(X, D, a, b, N, cfg)
        # blended beat shape S (tapered weights) and the beat-free baseline B; target G = B + S
        tw = np.ones(L)
        e0 = max(1, int(0.15 * L))
        tw[:e0] = np.linspace(0, 1, e0 + 2)[1:-1]
        tw[-e0:] = np.linspace(1, 0, e0 + 2)[1:-1]
        Sn = np.zeros((T, C))
        den = np.zeros(T)
        k_ = np.arange(-a, b)
        for i, t in enumerate(D["beats"]):
            Sn[t + k_] += tw[:, None] * shape[i].reshape(C, L).T
            den[t + k_] += tw
        S = Sn / np.maximum(den, 1.0)[:, None]
        h = max(3, int(0.5 * D["rr"])) | 1
        B = uniform_filter1d(
            median_filter(X - S, size=(h, 1), mode="nearest"),
            max(3, int(D["rr"]) // 8),
            axis=0,
            mode="nearest",
        )
        R = X - B - S
        if ps + 1 < int(cfg["passes"]):  # pass 2: quiet windows re-ranked by the own residual, P <- RR
            if cfg["requiet"]:
                v = np.log((R[: m * Wq] ** 2).reshape(m, Wq, C).mean(1) + 1e-300).sum(1)
                qw = v <= np.quantile(v, cfg["q_frac"])
                quiet = np.zeros(T, bool)
                quiet[: m * Wq] = np.repeat(qw, Wq)
            Pb = int(round(D["rr"])) if D["n_gap_added"] >= 0 and 0.5 * P <= D["rr"] <= 2 * P else P
    # lam per window (2 RR) and lead by excess variance over the quiet floor; piecewise constant; lam < lam_min not written
    # sigma_c of the substantial-change rule: std of the signal around its beat-free baseline on the quiet cells (the
    # channel's beat-scale amplitude; the raw-value spread of a record with baseline wander is not its scale)
    sig_c = [
        float(np.std((X - B)[quiet, c])) if quiet.any() else float(np.std(X[:, c] - B[:, c]))
        for c in range(C)
    ]
    Wl = max(8, int(2 * D["rr"]))
    ml = T // Wl
    lam = np.zeros((T, C))
    lam_w = np.zeros((ml + 1, C))
    for c in range(C):
        v = np.array(
            [np.mean(R[i * Wl : min(T, (i + 1) * Wl), c] ** 2) for i in range(ml + 1) if i * Wl < T]
        )
        qq = quiet[np.minimum(np.arange(len(v)) * Wl + Wl // 2, T - 1)]
        vq = v[qq] if qq.sum() >= 5 else np.sort(v)[: max(5, int(cfg["q_frac"] * len(v)))]
        fl, thr = float(np.median(vq)), float(np.quantile(vq, cfg["q_hi"]))
        lw = np.clip(1.0 - fl / np.maximum(v, 1e-300), 0.0, float(cfg["cap"]))
        lw = np.where((lw >= float(cfg["lam_min"])) & (v > thr), lw, 0.0)
        lam_w[: len(lw), c] = lw
        lam[:, c] = (
            np.repeat(lw, Wl)[:T]
            if len(lw) * Wl >= T
            else np.concatenate([np.repeat(lw, Wl), np.full(T - len(lw) * Wl, lw[-1])])
        )
    Xh = X - lam * R
    info.update(
        P=int(Pb),
        n_beats=int(len(D["beats"])),
        K=int(D["K"]),
        rr=D["rr"],
        n_quiet_beats=D["n_quiet_beats"],
        n_gap_added=D["n_gap_added"],
        classes=[dict(n=M_["n"], r=M_["r"], sq=M_["sq"], hole_err=M_["hole_err"]) for M_ in D["mods"]],
        n_class=np.bincount(D["cl"], minlength=D["K"]).tolist(),
        sigma_c=sig_c,
        ncc_q=[float(x) for x in np.quantile(D["ncc"], [0.1, 0.5])],
        lam_mean=[float(x) for x in lam_w.mean(0)],
        lam_pos=[float(x) for x in (lam_w > 0).mean(0)],
    )
    if cfg["baseline"]:  # excess of the fast baseline part over the quiet windows
        Bs = uniform_filter1d(B, 3 * int(D["rr"]), axis=0, mode="nearest")
        Dd = B - Bs
        lamB = np.zeros((m, C))
        for c in range(C):
            v = (Dd[: m * Wq, c] ** 2).reshape(m, Wq).mean(1)
            vq = v[qw] if qw.sum() >= 3 else np.sort(v)[: max(3, int(cfg["q_frac"] * len(v)))]
            lb = np.clip(1.0 - float(np.median(vq)) / np.maximum(v, 1e-300), 0.0, float(cfg["capB"]))
            lamB[:, c] = np.where(
                (lb >= float(cfg["lam_min"])) & (v > float(np.quantile(vq, cfg["q_hi"]))), lb, 0.0
            )
        lt = np.zeros((T, C))
        lt[: m * Wq] = np.repeat(lamB, Wq, axis=0)
        Xh = Xh - (1.0 - lam) * lt * Dd  # the part of D still in x_hat after the shrink toward G = B + S
        info.update(
            lamB_mean=[float(x) for x in lamB.mean(0)], lamB_pos=[float(x) for x in (lamB > 0).mean(0)]
        )
    if cfg.get("sub"):  # substantial-change rule on the TOTAL correction of each written
        dlt = Xh - X  # window (2 RR grid): mean |correction| < sub sigma_c -> not written
        nd = 0
        for c in range(C):
            for i in range(0, T, Wl):
                w = dlt[i : i + Wl, c]
                if w.any() and float(np.mean(np.abs(w))) < float(cfg["sub"]) * sig_c[c]:
                    dlt[i : i + Wl, c] = 0.0
                    nd += 1
        Xh = X + dlt
        info["sub_drop"] = nd
    Xh = np.where(fin, Xh, X0)
    info["mod_frac"] = float(np.mean(np.abs(Xh - X0)[fin] > 0))
    return Xh, info


def ecg_hook(p, ctx, Y, flags, art, tag):
    """engine hook after finish2 (final call): Y (T, C) raw -> beat-manifold output; flags | written cells"""
    if not p or tag == "r1":
        return Y, flags, None
    try:
        Yh, info = beat_manifold(np.asarray(Y, np.float64), p, seed=0)
        obs = np.asarray(ctx.obs, bool)
        Yh = np.where(obs & np.isfinite(Yh), Yh, Y)
        flags = flags | (obs & (Yh != np.asarray(ctx.X_raw)))
        info["ok"] = True
    except Exception as ex:
        Yh, info = Y, dict(ok=False, err=repr(ex)[:300])
    if art:
        try:
            json.dump(info, open(os.path.join(art, f"c_ecg_{tag}.json"), "w"), default=float)
        except Exception:
            pass
    return Yh, flags, info


# ----------------------------------------------------------------------------------------------------------------------
# (2) multi-scale noise detector (s5_noise cand 'ms'; called from s5_noise.pre_fill in q1 calls)
#   residual   per channel the better (seeded-noise recall, selfcheck_common faults) of 'lin' = linear point residual
#              x_t - (x_{t-1} + x_{t+1}) / 2 and 'loc' = VAE r_loc = x - g_loc (Part C scaled units)   [D6]
#   statistic  windows W in `scales` (32, 64, 128, 256), stride W / 2: s = ln(window mean r^2 / median of the window means
#              within +-`local` cells)
#   threshold  per channel and scale, tail extrapolation: exponential upper tail fitted on the central quantiles
#              (P(s > x) = 0.5 exp(-(x - q50) / beta), beta = (q_hi - q50) / ln(0.5 / (1 - hi)), hi = `tail_hi` 0.9),
#              threshold at the per-window tail probability p* = budget / (2 * n_scales) (Bonferroni over the scales;
#              `budget` = expected share of falsely flagged cells per channel, 5e-4)
#   gate       channel on when the seeded noise recall >= `rmin` (0.3); discrete channels (A's channel_profile) skipped;
#              A's natural-score guard (theta `nat_theta`) on stair / discrete kinds drops natural-looking segments
#   segments   union of the flagged windows of all scales per channel (contiguous runs)
SIGMA_C = (
    {}
)  # per Part C call: sigma_c (selfcheck_common.scales, scaled units) for the substantial-change rule

MS_DEFAULTS = dict(
    scales=[32, 64, 128, 256],
    ms_local=1024,
    budget=5e-4,
    tail_hi=0.9,
    rmin=0.3,
    ms_srcs=["lin", "loc"],
    nat_theta=0.5,
    skip_discrete=True,
    use_guard=True,
    tail="mirror",
    ms_stat="mean",
)


def _ms_stat(r, ok, W, local, robust=False):
    """window statistic (stride W / 2): ln(window variance of r / local baseline); variance = mean r^2, or (robust) the
    window median of r^2 / 0.455 (insensitive to isolated natural steps); baseline floor 1e-3 x the channel's mean r^2
    """
    from scipy.ndimage import median_filter

    T = r.size
    st = max(1, W // 2)
    n = (T - W) // st + 1
    if n < 8:
        return np.full(0, np.nan), np.zeros(0, np.int64)
    y = np.where(ok, r * r, 0.0)
    cs = np.concatenate([[0.0], np.cumsum(y)])
    cn = np.concatenate([[0], np.cumsum(ok)])
    i0 = np.arange(n) * st
    s_ = cs[i0 + W] - cs[i0]
    n_ = cn[i0 + W] - cn[i0]
    g = n_ >= W // 2
    if g.sum() < 8:
        return np.full(n, np.nan), i0
    if robust:
        from numpy.lib.stride_tricks import sliding_window_view

        yv = sliding_window_view(np.where(ok, r * r, np.nan), W)[i0]
        with np.errstate(all="ignore"):
            wm = np.where(g, np.nanmedian(yv, 1) / 0.455, np.nan)
        fill = max(float(np.nanmedian(wm)), 1e-3 * float(y.sum() / max(ok.sum(), 1)), 1e-300)
    else:
        wm = np.where(g, s_ / np.maximum(n_, 1), np.nan)
        fill = float(np.nanmedian(wm))
    K = max(1, int(local) // st)
    loc = median_filter(np.where(g, wm, fill), size=2 * K + 1, mode="nearest")
    fl = max(
        (1e-3 if robust else 1e-6) * (fill if not robust else float(y.sum() / max(ok.sum(), 1))), 1e-300
    )
    return np.where(g, np.log(np.maximum(wm, fl) / np.maximum(loc, fl)), np.nan), i0


_GK = None


def _gamma_table():
    """ln-Gamma(kappa, 1 / kappa) quantile spreads: (kappa grid, q50 - q10 of ln G)"""
    global _GK
    if _GK is None:
        from scipy.stats import gamma

        k = np.exp(np.linspace(np.log(0.05), np.log(5000.0), 400))
        _GK = (k, np.log(gamma.ppf(0.5, k) / gamma.ppf(0.1, k)))
    return _GK


def _tail_thr(s, p_star, hi, model="gamma"):
    """per-window threshold at upper-tail probability p_star.  'gamma': window mean / baseline ~ Gamma(kappa, 1 / kappa),
    kappa from the LOWER half of s (q50 - q10; injected noise only raises s), threshold = q50 + ln(G_{1-p*} / G_.5);
    'exp': exponential upper tail fitted on q50..q_hi"""
    f = s[np.isfinite(s)]
    if f.size < 20:
        return np.inf, None
    q10, q50, qh = np.quantile(f, [0.1, 0.5, hi])
    if model == "gamma":
        from scipy.stats import gamma

        kg, dg = _gamma_table()
        d = max(float(q50 - q10), 1e-6)
        kap = float(np.interp(-d, -dg, kg))  # dg decreases with kappa
        return float(q50 + np.log(gamma.ppf(1.0 - p_star, kap) / gamma.ppf(0.5, kap))), dict(
            q50=float(q50), kappa=kap
        )
    if model == "mirror":  # exponential upper tail whose decay is read off the LOWER half
        beta = max(float(q50 - q10), 1e-6) / np.log(
            5.0
        )  # (q50 - q10 = beta ln 5; injected noise only raises s)
        return float(q50 + beta * np.log(0.5 / p_star)), dict(q50=float(q50), beta=float(beta))
    beta = max(float(qh - q50), 1e-6) / np.log(0.5 / (1.0 - hi))
    return float(q50 + beta * np.log(0.5 / p_star)), dict(q50=float(q50), beta=float(beta))


def _resid(src, X, gl, okc):
    """(T,) residual of one channel; X (T,) scaled with NaN, gl (T,) g_loc"""
    if src == "lin":
        r = np.full(X.size, np.nan)
        r[1:-1] = X[1:-1] - 0.5 * (X[:-2] + X[2:])
        ok = okc.copy()
        ok[1:-1] &= okc[:-2] & okc[2:]
        ok[[0, -1]] = False
    else:
        r = X - gl
        ok = okc.copy()
    ok &= np.isfinite(r)
    return np.where(ok, r, 0.0), ok


def _flag(r, ok, cfg, thr_by_W, robust=False):
    T = r.size
    cov = np.zeros(T, bool)
    for W in cfg["scales"]:
        thr = thr_by_W.get(W, np.inf)
        if not np.isfinite(thr):
            continue
        s, i0 = _ms_stat(r, ok, int(W), cfg["ms_local"], robust)
        for i in i0[np.nan_to_num(s, nan=-np.inf) >= thr]:
            cov[i : i + int(W)] = True
    return cov


def detect_ms(ctx, xw, e, M1, cfg0, art, alpha, g_loc=None, cell=None):
    from .selfcheck_common import trusted_mask, plan, batches, apply
    from . import s5_noise as S5

    cfg = dict(MS_DEFAULTS)
    cfg.update({k: v for k, v in cfg0.items() if k in MS_DEFAULTS})
    T, C = xw.shape
    obs = np.asarray(ctx.obs, bool) & np.isfinite(xw) & ~np.asarray(M1, bool)
    gl = np.asarray(g_loc, np.float64) if g_loc is not None else np.asarray(xw - e, np.float64)
    jz = S5._judges(cfg0, art)
    acc, acc_src = S5._accepted(ctx, cfg0, jz)
    l3 = (
        np.asarray(jz["lfdr_J3"], float)
        if (jz is not None and "lfdr_J3" in jz.files and jz["lfdr_J3"].shape == (T, C))
        else None
    )
    pi = np.asarray(ctx.pi if getattr(ctx, "pi", None) is not None else np.ones((T, C)), float)
    rel = cfg0.get("rel") or str(ctx.run_id)
    tr = trusted_mask(np.where(obs, xw, np.nan), pi, acc, l3, M1)
    F = plan(np.where(obs, xw, np.nan), tr, "noise", rel)
    Bt = batches(F)
    from .selfcheck_common import scales as _scales

    SIGMA_C.clear()
    SIGMA_C.update(
        {c: float(v) for c, v in enumerate(_scales(np.where(obs, xw, np.nan), tr)[0])}
    )  # scaled units
    kinds = {}
    nat_err = None
    if cfg["skip_discrete"] or cfg["use_guard"]:
        try:
            from . import natural_event as NEV

            NEV.get_model(
                ctx, art=art
            )  # cached on ctx (A's model reads <art>/{mc_std,mc_ml,state_r2s}.npz)
            prof = NEV.channel_profile(ctx)
            kinds = {
                c: (
                    prof[c]["kind"]
                    if isinstance(prof, (list, dict)) and isinstance(prof[c], dict)
                    else str(prof[c])
                )
                for c in range(C)
            }
        except Exception as ex:
            nat_err = repr(ex)[:200]  # a few values >= 95 % of the time)
            for c in range(C):
                v = xw[obs[:, c], c]
                u, n_ = np.unique(v, return_counts=True)
                top = np.sort(n_)[::-1]
                kinds[c] = (
                    "discrete"
                    if (u.size <= 20 or (top[:5].sum() >= 0.95 * max(v.size, 1)))
                    else "continuous"
                )
    p_star = float(cfg["budget"]) / (2.0 * len(cfg["scales"]))
    ch, found = {}, []
    for c in range(C):
        if cfg["skip_discrete"] and kinds.get(c) == "discrete":
            ch[c] = dict(on=False, kind="discrete")
            continue
        best = None
        for src, rob in [
            (a_, b_)
            for a_ in cfg["ms_srcs"]
            for b_ in ((False, True) if cfg["ms_stat"] == "auto" else (cfg["ms_stat"] == "median",))
        ]:
            r, ok = _resid(src, xw[:, c], gl[:, c], obs[:, c])
            thr = {}
            nul = {}
            for W in cfg["scales"]:
                s, _ = _ms_stat(r, ok, int(W), cfg["ms_local"], rob)
                thr[W], nul[W] = _tail_thr(s, p_star, float(cfg["tail_hi"]), cfg["tail"])
            hit = tot = 0
            for bt in Bt:
                fb = [f for f in bt if f.c == c]
                if not fb:
                    continue
                xf, _w = apply(np.where(obs, xw, np.nan), fb, rel)
                if src == "lin":
                    rf, okf = _resid("lin", xf[:, c], gl[:, c], obs[:, c])
                else:
                    rf, okf = r + np.where(ok, xf[:, c] - xw[:, c], 0.0), ok
                cov = _flag(rf, okf, cfg, thr, rob)
                for f in fb:
                    tot += 1
                    hit += int(cov[f.s : f.e].mean() >= 0.5)
            rec = hit / tot if tot else 0.0
            rr = dict(
                src=src,
                robust=rob,
                recall=rec,
                n_faults=tot,
                thr={str(k): v for k, v in thr.items()},
                kind=kinds.get(c),
            )
            if best is None or rec > best[0]["recall"] + 1e-9:
                best = (rr, r, ok, thr)
        rr, r, ok, thr = best
        rob = rr["robust"]
        rr["on"] = bool(rr["recall"] >= float(cfg["rmin"]))
        ch[c] = rr
        if not rr["on"]:
            continue
        cov = _flag(r, ok, cfg, thr, rob)
        cov &= obs[:, c]
        i = 0
        idx = np.flatnonzero(np.diff(np.concatenate([[0], cov.astype(np.int8), [0]])))
        for s0, e0 in zip(idx[::2], idx[1::2]):
            found.append((c, int(s0), int(e0), 1.0, rr["src"]))
    n_raw = len(found)
    gdrop = 0
    if cfg["use_guard"] and found and kinds and nat_err is None:
        try:
            from . import natural_event as NEV
            from .segment import Seg2

            gi = [k for k, f in enumerate(found) if kinds.get(f[0]) in ("discrete", "stair")]
            if gi:
                sg = [
                    Seg2(int(found[k][0]), int(found[k][1]), int(found[k][2]), "noise", {}, 1.0)
                    for k in gi
                ]
                drop = np.asarray(NEV.guard(ctx, sg, float(cfg["nat_theta"])), bool)
                dk = {gi[j] for j in np.flatnonzero(drop)}
                gdrop = len(dk)
                found = [f for k, f in enumerate(found) if k not in dk]
        except Exception as ex:
            nat_err = "guard: " + repr(ex)[:200]
    info = dict(
        cand="ms",
        acc_src=acc_src,
        n_faults=len(F),
        p_star=p_star,
        trusted_frac=float(tr.mean()),
        channels={str(c): ch[c] for c in ch},
        n_on=int(sum(1 for v in ch.values() if v.get("on"))),
        n_found=len(found),
        n_found_raw=n_raw,
        guard_drop=gdrop,
        nat_err=nat_err,
        cells_found=int(sum(e_ - s for c, s, e_, sc, v in found)),
    )
    return found, info
