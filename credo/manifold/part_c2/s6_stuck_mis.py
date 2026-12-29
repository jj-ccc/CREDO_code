import os
import numpy as np

DEF = dict(stuck=None, mis=None)
DEF_STUCK = dict(
    len_rule="q999",
    res=True,
    choose="selfcheck",
    cands=("hold", "fill", "blend", "lin", "bridge"),
    min_len=8,
    per="c",
    coflat=0.5,
    min_cands=0,
    chan_alpha=None,
    max_p0=None,
    res_p0=None,
    n_seed=20,
    nat_guard=None,
)
DEF_MIS = dict(
    cands=("lin", "ghat", "ridge", "bridge", "gbridge"),
    per="b",
    partner_obs=0.8,
    transplant=False,
    only=None,
    flank_k=1,
    v5_margin=None,
)
FLANK_K = 1  # cells per side averaged for the flank residual (mis.flank_k)
CLS = (16, 64, 256)
BKT = ((1, 4), (4, 16), (16, 64), (64, 10**9))


def parse(cfg):
    cfg = dict(DEF, **(cfg or {}))
    if cfg["stuck"] is not None and cfg["stuck"] is not False:
        cfg["stuck"] = dict(DEF_STUCK, **(cfg["stuck"] if isinstance(cfg["stuck"], dict) else {}))
    if cfg["mis"] is not None and cfg["mis"] is not False:
        cfg["mis"] = dict(DEF_MIS, **(cfg["mis"] if isinstance(cfg["mis"], dict) else {}))
    return cfg


def rel_of(art, run_id=""):
    try:
        return "/".join(os.path.normpath(art).split(os.sep)[-4:])
    except Exception:
        return str(run_id)


def eq_runs(x, ob):
    """(starts, ends) of maximal runs of equal consecutive observed values (length >= 2), ends exclusive"""
    same = ob[1:] & ob[:-1] & (x[1:] == x[:-1])
    d = np.diff(np.r_[0, same.astype(np.int8), 0])
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return s, e + 1


def len_thr(x, ob, rule):
    if rule == "min8":
        return 0.0
    s, e = eq_runs(x, ob)
    L = e - s
    n1 = int(ob.sum()) - int(L.sum())  # singleton runs
    if n1 + L.size == 0:
        return np.inf
    allL = np.r_[np.ones(max(n1, 0)), L]
    return float(np.quantile(allL, 0.999))


def runs_of(m):
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def ridge_all(X0, obs, partners, isolated):
    """(T, C) cross-channel Huber-ridge prediction (part_a.probes: top-3 partners, lags -2..2); NaN when not available"""
    from ..part_a import probes as P

    T, C = X0.shape
    G = np.full((T, C), np.nan)
    if partners is None:
        return G
    for c in range(C):
        ch = [int(p) for p in partners[c] if p >= 0]
        if (isolated is not None and isolated[c]) or not ch:
            continue
        rows = np.flatnonzero(obs[:, c])
        if rows.size < 4 * (len(ch) * len(P.LAGS) + 1):
            continue
        if rows.size > P.FIT_MAX_ROWS:
            rows = rows[np.linspace(0, rows.size - 1, P.FIT_MAX_ROWS).astype(np.int64)]
        A = P._lagged(X0, ch)
        G[:, c] = A @ P.huber_ridge(A[rows], X0[rows, c])
        del A
    return G


def _nearest(vis, c, s, e, a_left=None):
    """nearest visible cell left of s (or a_left when given) and right of e - 1 in channel c; None when there is none"""
    T = vis.shape[0]
    if a_left is not None:
        a = a_left if vis[a_left, c] else None
    else:
        lv = np.flatnonzero(vis[:s, c])
        a = int(lv[-1]) if lv.size else None
    rv = np.flatnonzero(vis[e:, c])
    b = int(e + rv[0]) if rv.size else None
    return a, b


def _flank_bridge(X, vis, G, c, s, e, a_left=None):
    """G[s:e] + linear interpolation (in time) of the residual X - G at the nearest visible cells on both sides (a_left = a
    fixed left anchor); one-sided at edges"""
    a, b = _nearest(vis, c, s, e, a_left)
    a = a if a is not None and np.isfinite(G[a, c]) else None
    b = b if b is not None and np.isfinite(G[b, c]) else None
    if a is None and b is None:
        return G[s:e, c].copy()
    k = max(1, int(FLANK_K))

    def res(i, step):  # mean residual over <= k contiguous visible cells from i outwards
        out = []
        j = i
        while 0 <= j < X.shape[0] and len(out) < k and vis[j, c] and np.isfinite(G[j, c]):
            out.append(X[j, c] - G[j, c])
            j += step
        return float(np.mean(out)) if out else X[i, c] - G[i, c]

    l = res(a, -1) if a is not None else res(b, 1)
    r = res(b, 1) if b is not None else l
    ta = a if a is not None else s - 1
    tb = b if b is not None else e
    w = (np.arange(s, e) - ta) / max(tb - ta, 1)
    return G[s:e, c] + l + (r - l) * w


def _lin(X, vis, c, s, e, a_left=None):
    a, b = _nearest(vis, c, s, e, a_left)
    if a is None and b is None:
        return np.zeros(e - s)
    l = X[a, c] if a is not None else X[b, c]
    r = X[b, c] if b is not None else l
    ta = a if a is not None else s - 1
    tb = b if b is not None else e
    return l + (r - l) * (np.arange(s, e) - ta) / max(tb - ta, 1)


def lag_var(X, tr, c, lags):
    """robust variance of trusted increments x(t + k) - x(t) for k in lags"""
    out = np.zeros(len(lags))
    x = X[:, c]
    for i, k in enumerate(lags):
        ok = tr[k:, c] & tr[:-k, c]
        d = (x[k:] - x[:-k])[ok]
        out[i] = (1.4826 * np.median(np.abs(d - np.median(d)))) ** 2 if d.size > 16 else np.nan
    if np.isnan(out).all():
        return np.zeros(len(lags))
    good = np.isfinite(out)
    return np.interp(np.arange(len(lags)), np.flatnonzero(good), out[good])


class _Blend:
    def __init__(self, X, tr, C, Lmax):
        self.lags = np.unique(np.r_[np.arange(1, 33), np.geomspace(33, max(Lmax, 34), 24).astype(int)])
        self.v = {}
        self.X, self.tr = X, tr

    def sd2(self, c, k):
        if c not in self.v:
            self.v[c] = lag_var(self.X, self.tr, c, self.lags)
        return np.interp(k, self.lags, self.v[c])


def _cls(L):
    return int(np.argmin(np.abs(np.log(L) - np.log(np.array(CLS)))))


def _bkt(L):
    return next(j for j, (lo, hi) in enumerate(BKT) if lo <= L < hi)


def _cand_stuck(X, vis, G, Gr, bl, sf2, c, s, e, names):
    """repair values for cells s+1..e-1 of a run anchored at s"""
    tt = np.arange(s + 1, e)
    out = {}
    xs = X[s, c]
    for nm in names:
        if nm == "hold":
            out[nm] = np.full(tt.size, xs)
        elif nm == "fill":
            out[nm] = G[tt, c]
        elif nm == "blend":
            k = (tt - s).astype(float)
            d2 = bl.sd2(c, k)
            w = sf2 / (sf2 + d2) if sf2 > 0 else np.zeros(tt.size)
            out[nm] = w * xs + (1 - w) * G[tt, c]
        elif nm == "lin":
            out[nm] = _lin(X, vis, c, s + 1, e, a_left=s)
        elif nm == "bridge":
            if Gr is not None and np.isfinite(Gr[np.r_[s, tt], c]).all():
                out[nm] = _flank_bridge(X, vis, Gr, c, s + 1, e, a_left=s)
    return out


def apply(ctx, Y, flags, fill_fn, M1, stair, art, cfg, meta, extra_mis=None):
    """post-step; returns (Y, flags) (copies when anything changes)"""
    from .selfcheck_common import trusted_mask, plan, batches
    from ..part_a.channels import CONT

    global FLANK_K
    FLANK_K = 1  # stuck repairs: single anchor cell
    cfg = parse(cfg)
    if (cfg["stuck"] is None and cfg["mis"] is None) or fill_fn is None:
        return Y, flags
    obs, med, q = np.asarray(ctx.obs, bool), ctx.med, ctx.q
    Y = np.array(Y, np.float64, copy=True)
    X = np.where(obs, (Y - med) / q, np.nan)  # the v5 output (= dirty where v5 wrote nothing), scaled
    T, C = X.shape
    rel = rel_of(art, getattr(ctx, "run_id", ""))
    flags = np.array(flags, bool, copy=True)
    unwritten = obs & (Y == ctx.X_raw)
    acc = obs & ~unwritten  # cells v5 rewrote (accepted segments / rows)
    lf3 = None
    try:
        jp = os.path.join(art, "v6_judges.npz")
        if not os.path.exists(jp):
            jp = os.path.join(art, "judges.npz")
        if os.path.exists(jp):
            z = np.load(jp)
            lf3 = z["lfdr_J3"] if "lfdr_J3" in z.files else None
    except Exception:
        lf3 = None
    tr = trusted_mask(X, ctx.pi, acc, lf3, M1)
    info = {
        "j3_guard": lf3 is not None
    }  # trusted region: J3 guard used (v6_judges.npz / judges.npz found)
    ctype = getattr(ctx, "ctype", None)
    st_on = np.zeros(C, bool) if stair is None else np.asarray(stair, bool)
    # ------------------------------------------------------------------------ stuck candidates
    cands = []
    S = cfg["stuck"]
    if S:
        Z = np.zeros((T, C), bool)  # zero first differences between observed cells
        Z[1:] = obs[1:] & obs[:-1] & (X[1:] == X[:-1])
        live = [
            k for k in range(C) if obs[:, k].sum() > 1 and Z[:, k].sum() < 0.99 * (obs[:, k].sum() - 1)
        ]
        n_co = 0
        n_p0 = []
        p0s = {}
        for c in range(C):
            if (ctype is not None and ctype[c] != CONT) or st_on[c]:
                continue
            pt = tr[1:, c] & tr[:-1, c]
            p0c = float((Z[1:, c] & pt).sum()) / float(pt.sum()) if pt.sum() >= 100 else np.nan
            p0s[c] = p0c
            if S["max_p0"] is not None and p0c > float(
                S["max_p0"]
            ):  # flat-prone channel (exact repeats common): skip
                n_p0.append(c)
                continue
            thr = max(float(S["min_len"]), len_thr(X[:, c], obs[:, c], S["len_rule"]))
            s_, e_ = eq_runs(X[:, c], obs[:, c])
            for s, e in zip(s_.tolist(), e_.tolist()):
                if e - s >= thr and unwritten[s:e, c].all():
                    oth = [k for k in live if k != c]
                    if (
                        S["coflat"] is not None
                        and oth
                        and float((Z[s + 1 : e][:, oth].mean(0) > 0.8).mean()) >= float(S["coflat"])
                    ):
                        n_co += (
                            1  # a system-wide flat (most other channels frozen too): not a sensor fault
                        )
                        continue
                    cands.append((c, s, e))
    if S and int(S["min_cands"]) > 0:  # channel gate: repeated freezes (>= min_cands candidate runs)
        cnt = {}
        for c, _, _ in cands:
            cnt[c] = cnt.get(c, 0) + 1
        cands = [x for x in cands if cnt[x[0]] >= int(S["min_cands"])]
    hid0 = ~obs
    for c, s, e in cands:
        hid0[s + 1 : e, c] = True
    Xin = np.where(obs, X, np.nan)
    G = np.asarray(fill_fn(Xin, hid0), np.float64)  # completion forward for the real cells
    Gr = None
    if (S and "bridge" in S["cands"]) or (
        cfg["mis"] and ({"ridge", "bridge"} & set(cfg["mis"]["cands"]))
    ):
        Gr = ridge_all(ctx.X0, obs, getattr(ctx, "partners", None), getattr(ctx, "isolated", None))
    vis = obs & ~hid0
    # ------------------------------------------------------------------------ stuck self-check + repair
    if S and cands:
        chans = sorted(set(c for c, _, _ in cands))
        F = plan(X, tr, "stuck", rel, channels=chans, n_per=max(20, int(S["n_seed"])))
        null = {c: [] for c in chans}
        sse = {}  # (c, cls) -> {name: [sse, n]}
        f2 = {c: [0.0, 0] for c in chans}
        recs = []
        for bt in batches(F):
            H = hid0.copy()
            for f in bt:
                H[f.s + 1 : f.e, f.c] = True
            Gs = np.asarray(fill_fn(np.where(H, np.nan, Xin), H), np.float64)
            for f in bt:
                tt = np.arange(f.s + 1, f.e)
                if tt.size == 0:
                    continue
                truth = X[tt, f.c]
                null[f.c].append(float(np.mean(np.abs(truth - Gs[tt, f.c]))))
                f2[f.c][0] += float(np.sum((Gs[tt, f.c] - truth) ** 2))
                f2[f.c][1] += tt.size
                recs.append(
                    (
                        f,
                        Gs[:, f.c].copy() if False else None,
                        tt,
                        Gs[tt, f.c].copy(),
                        Gs[f.s, f.c],
                        Gs[min(f.e, T - 1), f.c],
                    )
                )
        sf2 = {c: (f2[c][0] / f2[c][1] if f2[c][1] else 0.0) for c in chans}
        Lmax = max([e - s for _, s, e in cands] + [256])
        bl = _Blend(X, tr, C, Lmax)
        visS = obs.copy()
        for f, _, tt, g_t, g_s, g_e in recs:
            Gloc = np.full((T, 1), np.nan)
            Gloc[tt, 0] = g_t
            Xc = X[:, f.c : f.c + 1]
            Grc = Gr[:, f.c : f.c + 1] if Gr is not None else None
            cv = _cand_stuck(
                Xc,
                visS[:, f.c : f.c + 1],
                Gloc,
                Grc,
                bl_proxy(bl, f.c),
                sf2[f.c],
                0,
                f.s,
                f.e,
                S["cands"],
            )
            truth = X[tt, f.c]
            key = (f.c if S["per"] == "c" else -1, _cls(f.e - f.s))
            d = sse.setdefault(key, {})
            for nm, v in cv.items():
                a = d.setdefault(nm, [0.0, 0])
                a[0] += float(np.sum((v - truth) ** 2))
                a[1] += tt.size
        thr95 = {c: (float(np.quantile(null[c], 0.95)) if len(null[c]) >= 5 else np.inf) for c in chans}
        ok_ch = None
        if (
            S["chan_alpha"] is not None
        ):  # channel test: more residual-confirmed freezes than the 5 % chance rate
            from math import comb

            nc, npass = {}, {}
            for c, s, e in cands:
                nc[c] = nc.get(c, 0) + 1
                npass[c] = npass.get(c, 0) + int(
                    float(np.mean(np.abs(X[s, c] - G[s + 1 : e, c]))) > thr95[c]
                )
            pv = {
                c: sum(
                    comb(nc[c], k) * 0.05**k * 0.95 ** (nc[c] - k) for k in range(npass[c], nc[c] + 1)
                )
                for c in nc
            }
            ok_ch = {c for c in nc if npass[c] > 0 and pv[c] < float(S["chan_alpha"])}
            info["stuck_chan"] = {str(c): [nc[c], npass[c], round(pv[c], 5)] for c in nc}
        n_rep, n_cells, by = 0, 0, {}
        n_nat = 0
        for c, s, e in cands:
            tt = np.arange(s + 1, e)
            mres = float(np.mean(np.abs(X[s, c] - G[tt, c])))
            if ok_ch is not None and c not in ok_ch:
                continue
            skip_res = S["res_p0"] is not None and p0s.get(c, np.nan) < float(
                S["res_p0"]
            )  # exact repeats rare: length decisive
            if S["res"] and not skip_res and not mres > thr95[c]:
                continue
            if S["choose"] == "selfcheck":
                d = sse.get((c if S["per"] == "c" else -1, _cls(e - s)), {})
                full = [nm for nm in d if d[nm][1] == max(v[1] for v in d.values())]
                nm = min(full, key=lambda k: d[k][0]) if full else "hold"
            else:
                nm = S["choose"]
            if nm == "hold":
                continue
            cv = _cand_stuck(X, vis | hid0 & obs, G, Gr, bl, sf2.get(c, 0.0), c, s, e, (nm,))
            if nm not in cv:
                continue
            v = cv[nm]
            if S.get("nat_guard"):
                from .natural_event import (
                    plateau_consistency as _pc,
                    get_model as _gm,
                )  # repair moves far -> natural flat

                _ng = S["nat_guard"]
                _nm = _gm(ctx, art=art)
                _r = _pc(_nm, c, s, e)
                _sr = getattr(_nm, "_mlsr", {}).get(c, np.nan)
                if (
                    _r["ok"]
                    and _r["frac"] < float(_ng.get("frac", 0.05))
                    and _sr > 0
                    and float(np.nanmean(np.abs(v * q[c] + med[c] - ctx.X_raw[tt, c])))
                    > float(_ng.get("wr", 8.0)) * _sr
                ):
                    n_nat += 1
                    continue
            Y[tt, c] = v * q[c] + med[c]
            flags[tt, c] |= Y[tt, c] != ctx.X_raw[tt, c]
            n_rep += 1
            n_cells += tt.size
            by[nm] = by.get(nm, 0) + 1
        if S.get("nat_guard"):
            info["stuck_nat_guard"] = n_nat
        info["stuck"] = dict(
            n_cand=len(cands),
            n_coflat=n_co,
            p0_skip=n_p0,
            n_rep=n_rep,
            cells=n_cells,
            by=by,
            n_faults=len(F),
            choice={f"{k[0]}_{CLS[k[1]]}": min(v, key=lambda m: v[m][0]) for k, v in sse.items() if v},
        )
    # ------------------------------------------------------------------------ missing candidates
    Mm = cfg["mis"]
    FLANK_K = int(Mm["flank_k"]) if Mm else 1
    xnew = (extra_mis or {}).get("_new")
    mc = (
        (list(Mm["cands"]) + [k for k in xnew["names"] if k not in Mm["cands"]])
        if (Mm and xnew)
        else (Mm["cands"] if Mm else None)
    )
    if Mm and xnew and (~obs).any():
        xnew["prep"](X, obs, tr, rel, _bkt)
        info["d_mis"] = xnew["info"]
    if Mm and (~obs).any():
        chans = [c for c in range(C) if (~obs[:, c]).any() and obs[:, c].sum() > 64]
        pav = (getattr(ctx, "partners", None), obs, Mm["partner_obs"])
        F = plan(X, tr, "hole", rel, channels=chans)
        hrec = {}  # key -> list of {name: sse} per hole
        real = {c: list(zip(*runs_of(~obs[:, c]))) for c in chans} if Mm["transplant"] else {}
        for bt in batches(F):
            H = hid0.copy()
            for f in bt:
                H[f.s : f.e, f.c] = True
                rr = real.get(f.c)
                if rr:  # transplant: the other channels' missingness of a real gap of this channel
                    L = f.e - f.s
                    ok = [r for r in rr if r[1] - r[0] >= L] or [max(rr, key=lambda r: r[1] - r[0])]
                    a = int(ok[(f.seed * 7919 + f.s) % len(ok)][0])
                    n = min(L, T - a)
                    H[f.s : f.s + n, :] |= ~obs[a : a + n, :]
            Gs = np.asarray(fill_fn(np.where(H, np.nan, Xin), H), np.float64)
            visH = obs & ~H
            for f in bt:
                cv = _cand_mis(
                    X, visH, Gs, Gr, f.c, f.s, f.e, mc, extra_mis, H, pav=(pav[0], visH, pav[2])
                )
                truth = X[f.s : f.e, f.c]
                key = (f.c if Mm["per"] == "cb" else -1, _bkt(f.e - f.s))
                hrec.setdefault(key, []).append(
                    {nm: float(np.sum((v - truth) ** 2)) for nm, v in cv.items()}
                )
        n_by, picks = {}, {}
        from ..prep import bench_r0 as _r0f

        R0raw = _r0f(
            np.asarray(ctx.X_raw, np.float64)
        )  # = R0 exactly as prepare / finish2 (linear interpolation), raw units
        for c in range(C):
            ms, me = runs_of(~obs[:, c])
            for s, e in zip(ms.tolist(), me.tolist()):
                key = (c if Mm["per"] == "cb" else -1, _bkt(e - s))
                cv = _cand_mis(X, vis, G, Gr, c, s, e, mc, extra_mis, hid0, pav=pav)
                nm = _pick(hrec.get(key, []), set(cv))
                if xnew:
                    from .trackA_fill import mis_keep_old as _mko

                    nm = _mko(nm, hrec.get(key, []), cv, xnew, _pick, key[1])
                if nm is None or (Mm["only"] is not None and nm not in Mm["only"]):
                    continue  # keep the v5 value
                if Mm["v5_margin"] is not None and nm in ("lin", "ghat", "gbridge"):
                    # a within-channel / VAE choice overrides v5's own bucket choice (R0 or its completion) only with a clear
                    # self-check margin: SSE(nm) < v5_margin x SSE(v5's choice) on the holes carrying both
                    v5c = "lin" if np.array_equal(Y[s:e, c], R0raw[s:e, c]) else "ghat"
                    if nm == v5c:
                        continue
                    both = [r for r in hrec.get(key, []) if nm in r and v5c in r]
                    if not both or not sum(r[nm] for r in both) < float(Mm["v5_margin"]) * sum(
                        r[v5c] for r in both
                    ):
                        continue
                if nm != "lin":
                    picks[(key, nm)] = picks.get((key, nm), 0) + 1
                Y[s:e, c] = cv[nm] * q[c] + med[c]
                n_by[nm] = n_by.get(nm, 0) + (e - s)
        hs = {}
        for k, v in hrec.items():
            d = {}
            for r in v:
                for nm, x in r.items():
                    a = d.setdefault(nm, [0.0, 0])
                    a[0] += x
                    a[1] += 1
            hs[f"{k[0]}_{k[1]}"] = {nm: [round(a[0], 3), a[1]] for nm, a in d.items()}
        info["mis"] = dict(
            cells=n_by,
            n_holes=len(F),
            hole_sse=hs,
            choice={f"{k[0]}_{k[1]}": _pick(v, set(Mm["cands"])) for k, v in hrec.items()},
        )
    meta.setdefault("s6", {}).update(info)
    return Y, flags


class bl_proxy:
    """_Blend view for a single-channel slice (channel index 0 -> c)"""

    def __init__(self, bl, c):
        self.bl, self.c = bl, c

    def sd2(self, _c, k):
        return self.bl.sd2(self.c, k)


def _cand_mis(X, vis, G, Gr, c, s, e, names, extra=None, H=None, pav=None):
    """pav (partner_obs gate): (partners (C, 3), obs, min share) -> ridge / bridge only when the partners are observed on
    >= min share of the run (the self-check holes are dug in the own channel only, partners observed)"""
    out = {}
    if pav is not None and pav[0] is not None and pav[2] is not None:
        ch = [int(p) for p in pav[0][c] if p >= 0]
        if not ch or float(np.mean(pav[1][s:e][:, ch])) < float(pav[2]):
            names = [nm for nm in names if nm not in ("ridge", "bridge")]
    for nm in names:
        if nm == "lin":
            out[nm] = _lin(X, vis, c, s, e)
        elif nm == "ghat":
            out[nm] = G[s:e, c].copy()
        elif nm == "gbridge":
            out[nm] = _flank_bridge(X, vis, G, c, s, e)
        elif nm in ("ridge", "bridge"):
            if Gr is None or not np.isfinite(Gr[max(s - 1, 0) : min(e + 1, X.shape[0]), c]).all():
                continue
            out[nm] = Gr[s:e, c].copy() if nm == "ridge" else _flank_bridge(X, vis, Gr, c, s, e)
        elif extra and nm in extra:  # registered candidates: callable(X, vis, H, c, s, e) -> values
            v = extra[nm](X, vis, H, c, s, e)
            if v is not None:
                out[nm] = np.asarray(v, np.float64)
    return out


def m1_keep(hid, M0, obs, segs, lfdr, acc, peeled, rws, thr=None, pm=0):

    hid = np.array(hid, bool, copy=True)
    m0o = np.asarray(M0, bool) & np.asarray(obs, bool)
    T, C = hid.shape
    if thr is not None and len(segs):
        lf = np.where(np.isfinite(lfdr), lfdr, 1.0)
        for sg, l in zip(segs, lf):
            if l < thr:
                hid[sg.s : sg.e, sg.c] |= m0o[sg.s : sg.e, sg.c]
    if pm:
        A = np.zeros((T, C), bool)
        for sg, _ in peeled:
            A[max(0, sg.s - pm) : sg.e + pm, sg.c] = True
        for sg, a in zip(segs, acc):
            if a:
                A[max(0, sg.s - pm) : sg.e + pm, sg.c] = True
        if rws is not None:
            for a_, b_ in zip(np.asarray(rws[0]).tolist(), np.asarray(rws[1]).tolist()):
                A[max(0, a_ - pm) : b_ + pm, :] = True
        hid |= A & m0o
    return hid


def _pick(recs, avail):
    """least summed SSE over the holes on which every available candidate exists (None when no such hole)"""
    if not recs or not avail:
        return None
    names = set(avail)
    for r in recs:
        if not names - set(r):
            break
    else:  # no hole carries all: drop the rarest candidates until one does
        cnt = {nm: sum(1 for r in recs if nm in r) for nm in names}
        names = {nm for nm in names if cnt[nm] == max(cnt.values())}
    tot = {nm: 0.0 for nm in names}
    n = 0
    for r in recs:
        if names <= set(r):
            n += 1
            for nm in names:
                tot[nm] += r[nm]
    return min(sorted(tot), key=lambda k: tot[k]) if n else None


# ------------------------------------------------------------------------------------- S2 pullback_ens registrations
def _interp_vis(Xs, vis):
    """per channel: visible values, hidden / missing cells linearly interpolated (constant at the ends)"""
    Z = np.array(Xs, np.float64, copy=True)
    t = np.arange(Z.shape[0])
    for c in range(Z.shape[1]):
        v = vis[:, c]
        if v.all() or not v.any():
            if not v.any():
                Z[:, c] = 0.0
            continue
        Z[~v, c] = np.interp(t[~v], t[v], Z[v, c])
    return Z


def _ens_ridge(ens, Xs, H, bridge):
    from ..part_a import probes as P

    ctx = ens.ctx
    T, C = Xs.shape
    vis = ens.obs & ~H & np.isfinite(Xs)
    if (
        getattr(ens, "_s6_beta", None) is None
    ):  # fitted once per cell on the observed cells (R0-filled partners)
        ens._s6_beta = {}
        part = getattr(ctx, "partners", None)
        iso = getattr(ctx, "isolated", None)
        for c in range(C):
            ch = [int(p) for p in part[c] if p >= 0] if part is not None else []
            if not ch or (iso is not None and iso[c]):
                continue
            rows = np.flatnonzero(ens.obs[:, c])
            if rows.size < 4 * (len(ch) * len(P.LAGS) + 1):
                continue
            if rows.size > P.FIT_MAX_ROWS:
                rows = rows[np.linspace(0, rows.size - 1, P.FIT_MAX_ROWS).astype(np.int64)]
            A = P._lagged(ctx.X0, ch)
            ens._s6_beta[c] = (ch, P.huber_ridge(A[rows], ctx.X0[rows, c]))
    Z = _interp_vis(Xs, vis)
    out = np.full((T, C), np.nan)
    for c, (ch, beta) in ens._s6_beta.items():
        hc = H[:, c]
        if not hc.any():
            continue
        g = P._lagged(Z, ch) @ beta
        ok = hc & (vis[:, ch].mean(1) >= 2.0 / 3.0)  # partners mostly visible at that time
        if bridge:
            gb = np.full(T, np.nan)
            for s, e in _runs_c(hc):
                l = Xs[s - 1, c] - g[s - 1] if s > 0 and vis[s - 1, c] else None
                r = Xs[e, c] - g[e] if e < T and vis[e, c] else None
                if l is None and r is None:
                    continue
                l = r if l is None else l
                r = l if r is None else r
                gb[s:e] = g[s:e] + l + (r - l) * np.arange(1, e - s + 1) / (e - s + 1)
            g = gb
        out[ok, c] = g[ok]
    return out


def _runs_c(h):
    d = np.diff(np.r_[0, h.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def register_s6(register):
    """pullback_ens registration ("part_c2.s6_stuck_mis:register_s6"): cross-channel Huber ridge (top-3 partners, lags
    -2..2, part_a.probes) as 'xridge', and its flank-anchored version (ridge + linear interpolation of the residuals at the
    two visible flank cells) as 'xbridge'; NaN where fewer than 2/3 of the partners are visible."""
    register("xridge", lambda ens, Xs, H: _ens_ridge(ens, Xs, H, False))
    register("xbridge", lambda ens, Xs, H: _ens_ridge(ens, Xs, H, True))
