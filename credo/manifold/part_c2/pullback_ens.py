import os
import time

import numpy as np

from . import s2_manifold as SM
from .fill import fill_predict, int_predict, run_lengths

REG = {}
BASE = ("vae", "j7", "ml_d4", "ml_d16", "mp", "lin", "spline", "quad", "hold", "chronos")
MIN_H = 5
N_PER = 40
MAX_HID = 0.04
CACHE = os.environ.get("CREDO_CACHE", "runs/manifold_cache")


def register(name, fn):
    """fn(ens, Xs, H) -> (T, C) float64 scaled prediction of the hidden cells (NaN = no value)"""
    REG[str(name)] = fn


def _runs_c(h):
    d = np.diff(np.r_[0, h.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def local_runs(Xs, H, obs, kind):
    """spline / quad / hold per hidden run from the visible cells around it"""
    Xs = np.asarray(Xs, np.float64)
    T, C = Xs.shape
    vis = np.asarray(obs, bool) & np.isfinite(Xs) & ~H
    out = np.full((T, C), np.nan)
    for c in range(C):
        v = vis[:, c]
        if not v.any():
            continue
        tv = np.flatnonzero(v)
        for s, e in _runs_c(~v):
            L = e - s
            i = np.searchsorted(tv, s)
            m = 4 if kind == "spline" else max(4, min(L, 64))
            lo, hi = tv[max(0, i - m) : i], tv[i : i + m]
            if kind == "hold" or lo.size + hi.size < 3:
                lv = Xs[lo[-1], c] if lo.size else Xs[hi[0], c]
                rv = Xs[hi[0], c] if hi.size else lv
                h = s + (L + 1) // 2
                out[s:h, c] = lv
                out[h:e, c] = rv
                continue
            tt = np.r_[lo, hi].astype(np.float64)
            yy = Xs[np.r_[lo, hi], c]
            q = np.arange(s, e, dtype=np.float64)
            if kind == "spline":
                from scipy.interpolate import CubicSpline

                cs = CubicSpline(tt, yy, bc_type="natural", extrapolate=True)
                p = cs(q)
                if not (lo.size and hi.size):  # one-sided (series edge): hold
                    p = np.full(L, yy[-1] if lo.size else yy[0])
            else:
                t0 = 0.5 * (tt[0] + tt[-1])
                sc = max(1.0, 0.5 * (tt[-1] - tt[0]))
                cf = np.polyfit((tt - t0) / sc, yy, 2 if (lo.size and hi.size) else 1)
                p = np.polyval(cf, (q - t0) / sc)
            out[s:e, c] = p
    return out


class PullbackEns:
    def __init__(self, ctx, fill_fn, loc_fn, stc, rel, tr, cands=None, info=None, lj3=None):
        self.ctx, self.fill_fn, self.loc_fn, self.rel, self.tr = ctx, fill_fn, loc_fn, rel, tr
        self.stc = set(int(c) for c in stc)
        self.obs = np.asarray(ctx.obs, bool)
        names = list(cands) if cands else list(BASE) + list(REG)
        self.names = list(dict.fromkeys(n for n in names if n in BASE or n in REG))
        self.base_info = dict(info or {}, candidates=self.names, n_per=N_PER, min_h=MIN_H)
        T, C = ctx.X.shape
        self.kind = np.array([2 if (c in self.stc) else 0 for c in range(C)])
        # standardisation of the manifold fits (trusted cells), periodic channels
        xr = np.asarray(ctx.X_raw, np.float64)
        self.med, self.sd = SM.standardize(xr, tr, self.obs)
        self.per = {}
        z = (xr - self.med) / self.sd
        for c in range(C):
            P, r = SM.acf_period(np.where(self.obs[:, c], z[:, c], np.nan), self.obs[:, c])
            if P >= 4 and r >= SM.ACF_MIN and T // P >= 4:
                self.per[c] = P
        self.k_ml = {4: 32, 16: 32}
        self.k_mp = {}
        self.chron = self._load_chronos()
        self.last = None
        self.reset()

    # ------------------------------------------------------------------------------------------- bookkeeping
    def reset(self):
        self.choice, self.sel, self.calls = None, {}, []

    def begin(self, missing_direct=False):
        from . import writeback as wb

        self.reset()
        wb.MISSING_DIRECT = bool(missing_direct)

    def end(self, o, art=None, tag="main"):
        import json
        from . import writeback as wb

        wb.MISSING_DIRECT = False
        s = self.summary()
        o["summary"]["pullback_ens"] = {k: s[k] for k in ("counts", "modes", "seconds") if k in s}
        if art:
            json.dump(
                s,
                open(os.path.join(art, f"pullback_ens_{tag}.json"), "w"),
                default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v),
            )
        return s

    def _load_chronos(self):
        p = os.path.join(CACHE, self.rel or "-", "chronos.npz")
        if not self.rel or not os.path.exists(p):
            return None
        try:
            d = np.load(p)
            return (
                {(int(c), int(s), int(e)): i for i, (c, s, e) in enumerate(d["segs"][:, :3].tolist())},
                d["q50"],
                d["off"],
            )
        except Exception:
            return None

    # ------------------------------------------------------------------------------------------- candidates
    def _z(self, Xs):
        xr = np.asarray(Xs, np.float64) * self.ctx.q + self.ctx.med
        return (xr - self.med) / self.sd

    def _unz(self, Z):
        return (Z * self.sd + self.med - self.ctx.med) / self.ctx.q

    def _ml(self, Xs, H, d, ks=None):
        Z = self._z(Xs)
        vis = self.obs & np.isfinite(Z) & ~H
        mdl = SM.LinModel(np.where(vis, Z, np.nan), vis, d, seed=7, n_sub=8000)
        if ks is None:
            return self._unz(mdl.fill(np.where(vis, Z, np.nan), vis, self.k_ml[d]))
        return {k: self._unz(mdl.fill(np.where(vis, Z, np.nan), vis, k)) for k in ks if k <= mdl.kmax}

    def _mp(self, Xs, H, ks=None):
        Z = self._z(Xs)
        vis = self.obs & np.isfinite(Z) & ~H
        T, C = Z.shape
        res = {} if ks else np.full((T, C), np.nan)
        for c, P in self.per.items():
            try:
                pm = SM.PerModel(np.where(vis[:, c], Z[:, c], np.nan), vis[:, c], P, seed=7)
            except Exception:
                continue
            if ks:
                for k in pm.ks():
                    res.setdefault(k, np.full((T, C), np.nan))[:, c] = pm.predict(Z[:, c], vis[:, c], k)
            else:
                res[:, c] = pm.predict(Z[:, c], vis[:, c], self.k_mp.get(c, 2))
        if ks:
            return {k: self._unz(v) for k, v in res.items()}
        return self._unz(res)

    def _chronos(self, Xs, H):
        T, C = Xs.shape
        out = np.full((T, C), np.nan)
        if self.chron is None:
            return out
        idx, q50, off = self.chron
        for c in range(C):
            for s, e in _runs_c(H[:, c]):
                i = idx.get((c, s, e))
                if i is not None:
                    out[s:e, c] = (q50[off[i] : off[i + 1]] - self.ctx.med[c]) / self.ctx.q[c]
        return out

    def candidates(self, Xs, H, need, tune=False):
        Xs = np.asarray(Xs, np.float64)
        H = np.asarray(H, bool)
        out, t = {}, {}
        for nm in need:
            t0 = time.time()
            if nm == "vae":
                out[nm] = np.asarray(self.fill_fn(Xs, H), np.float64)
            elif nm == "j7":
                out[nm] = np.asarray(self.loc_fn(Xs, H), np.float64)
            elif nm.startswith("ml_d"):
                d = int(nm[4:])
                if tune:
                    for k, v in self._ml(Xs, H, d, ks=(16, 32, 64)).items():
                        out[f"{nm}#k{k}"] = v
                else:
                    out[nm] = self._ml(Xs, H, d)
            elif nm == "mp":
                if not self.per:
                    continue
                if tune:
                    for k, v in self._mp(Xs, H, ks=True).items():
                        out[f"mp#k{k}"] = v
                else:
                    out[nm] = self._mp(Xs, H)
            elif nm == "lin":
                out[nm] = int_predict(Xs, H, self.obs, {c: None for c in self.stc})
            elif nm in ("spline", "quad", "hold"):
                out[nm] = local_runs(Xs, H, self.obs, nm)
            elif nm == "chronos":
                if self.chron is not None:
                    out[nm] = self._chronos(Xs, H)
            elif nm in REG:
                out[nm] = np.asarray(REG[nm](self, Xs, H), np.float64)
            t[nm] = round(time.time() - t0, 2)
        self._t = t
        return out

    # ------------------------------------------------------------------------------------------- selection
    def holes_plan(self, tag):
        """self-check holes of a split: planned on the construction-time trusted region (independent of H)"""
        from .selfcheck_common import plan

        xr = np.asarray(self.ctx.X_raw, np.float64)
        return [(f.c, f.s, f.e) for f in plan(xr, self.tr, "hole", f"{self.rel}|{tag}", n_per=N_PER)]

    def _holes(self, tag, H):
        T = self.ctx.X.shape[0]
        per_c = {}
        for c, s, e in self.holes_plan(tag):
            if not H[s:e, c].any():  # holes touching the hidden set dropped
                per_c.setdefault(c, []).append((c, s, e))
        nb = 1
        for c, hs in per_c.items():
            nb = max(nb, int(np.ceil(sum(e - s for _, s, e in hs) / max(1.0, MAX_HID * T))))
        bt = [[] for _ in range(nb)]
        for c, hs in per_c.items():
            for i, h in enumerate(hs):
                bt[i % nb].append(h)
        return [b for b in bt if b]

    def _sse(self, Xs, H, batches, C):
        """per candidate: sse (4, C), n (4, C), nh (4, C); per-hole cell values kept for the ensemble test"""
        S = {}
        cells = []  # (c, bucket, x, {name: pred})
        for holes in batches:
            Hk = np.array(H, bool, copy=True)
            for c, s, e in holes:
                Hk[s:e, c] = True
            cd = self.candidates(Xs, Hk, self.names, tune=True)
            for c, s, e in holes:
                b = SM.bucket_of(e - s)
                x = Xs[s:e, c]
                ok = np.isfinite(x)
                if not ok.any():
                    continue
                pr = {}
                for nm, g in cd.items():
                    p = g[s:e, c]
                    if np.isfinite(p[ok]).all():
                        pr[nm] = p[ok]
                        a = S.setdefault(nm, np.zeros((3, 4, C)))
                        a[0, b, c] += float(((p[ok] - x[ok]) ** 2).sum())
                        a[1, b, c] += ok.sum()
                        a[2, b, c] += 1
                cells.append((c, b, x[ok], pr))
        return S, cells

    def select(self, Xs, H):
        t0 = time.time()
        Xs = np.asarray(Xs, np.float64)
        H = np.asarray(H, bool)
        C = Xs.shape[1]
        SA, cellsA = self._sse(Xs, H, self._holes("pbeA", H), C)
        # tuned ranks (split A, pooled over channels)
        for d in (4, 16):
            ks = {
                k: SA[f"ml_d{d}#k{k}"][0].sum() / max(SA[f"ml_d{d}#k{k}"][1].sum(), 1)
                for k in (16, 32, 64)
                if f"ml_d{d}#k{k}" in SA
            }
            if ks:
                self.k_ml[d] = min(ks, key=ks.get)
        for c in self.per:
            ks = {}
            for nm, a in SA.items():
                if nm.startswith("mp#k") and a[1, :, c].sum() > 0:
                    ks[int(nm[4:])] = a[0, :, c].sum() / a[1, :, c].sum()
            if ks:
                self.k_mp[c] = min(ks, key=ks.get)

        def collapse(S, cells):  # keep the tuned rank only, under the plain candidate name
            keep = {}
            for nm, a in S.items():
                if "#k" in nm:
                    base, k = nm.split("#k")
                    want = self.k_ml.get(int(base[4:])) if base.startswith("ml_d") else None
                    if base == "mp":
                        a = a.copy()
                        for c in range(C):
                            if int(k) != self.k_mp.get(c, -1):
                                a[:, :, c] = 0
                        keep[base] = keep.get(base, 0) + a
                        continue
                    if int(k) == want:
                        keep[base] = a
                else:
                    keep[nm] = a
            cl = []
            for c, b, x, pr in cells:
                q = {}
                for nm, p in pr.items():
                    if "#k" in nm:
                        base, k = nm.split("#k")
                        if (base.startswith("ml_d") and int(k) == self.k_ml.get(int(base[4:]))) or (
                            base == "mp" and int(k) == self.k_mp.get(c, -1)
                        ):
                            q[base] = p
                    else:
                        q[nm] = p
                cl.append((c, b, x, q))
            return keep, cl

        SA, cellsA = collapse(SA, cellsA)
        SB, cellsB = collapse(*self._sse(Xs, H, self._holes("pbeB", H), C))
        names = sorted(set(SA) | set(SB))

        def mse_tab(S, c, b):
            out = {}
            for nm in names:
                if nm in S and S[nm][1, b, c] > 0:
                    out[nm] = S[nm][0, b, c] / S[nm][1, b, c]
            return out

        def pooled(S, key, b):
            out = {}
            for nm in names:
                if nm in S:
                    m = np.array([self.kind[c] == key for c in range(C)])
                    n = S[nm][1, b, m].sum()
                    if n > 0:
                        out[nm] = S[nm][0, b, m].sum() / n
            return out

        def nholes(S, c, b):
            return max((S[nm][2, b, c] for nm in S), default=0)

        choice = {}
        src = {}
        for c in range(C):
            for b in range(4):
                own = nholes(SA, c, b) >= MIN_H and nholes(SB, c, b) >= MIN_H
                if own:
                    mA, sel_cells = mse_tab(SA, c, b), [x for x in cellsB if x[0] == c and x[1] == b]
                else:
                    mA = pooled(SA, self.kind[c], b)
                    sel_cells = [x for x in cellsB if self.kind[x[0]] == self.kind[c] and x[1] == b]
                if not mA or not sel_cells:
                    choice[(c, b)] = ("best", ["vae"], [1.0])
                    src[(c, b)] = "none"
                    continue
                rk = sorted(mA, key=mA.get)
                top = rk[:3]
                w = np.array([1.0 / max(mA[n], 1e-12) for n in top])
                e1 = e3 = 0.0
                for _, _, x, pr in sel_cells:
                    if rk[0] in pr:
                        e1 += float(((pr[rk[0]] - x) ** 2).sum())
                    av = [i for i, n in enumerate(top) if n in pr]
                    if av:
                        ww = w[av] / w[av].sum()
                        e3 += float(((sum(ww[j] * pr[top[i]] for j, i in enumerate(av)) - x) ** 2).sum())
                mode = "top3" if (len(top) > 1 and e3 < e1) else "best"
                # final ranking / weights on A u B
                mAB = {}
                for nm in names:
                    if own:
                        ss = sum(S[nm][0, b, c] for S in (SA, SB) if nm in S)
                        nn = sum(S[nm][1, b, c] for S in (SA, SB) if nm in S)
                    else:
                        m = np.array([self.kind[k] == self.kind[c] for k in range(C)])
                        ss = sum(S[nm][0, b, m].sum() for S in (SA, SB) if nm in S)
                        nn = sum(S[nm][1, b, m].sum() for S in (SA, SB) if nm in S)
                    if nn > 0:
                        mAB[nm] = ss / nn
                rk = sorted(mAB, key=mAB.get)
                top = rk[:3] if mode == "top3" else rk[:1]
                ww = [1.0 / max(mAB[n], 1e-12) for n in top]
                choice[(c, b)] = (mode, top, (np.array(ww) / sum(ww)).tolist())
                src[(c, b)] = "channel" if own else "pooled"
        self.choice = choice
        self.sel = dict(
            choice={f"{c},{SM.BNAMES[b]}": v for (c, b), v in choice.items()},
            source={f"{c},{SM.BNAMES[b]}": v for (c, b), v in src.items()},
            k_ml=self.k_ml,
            k_mp=self.k_mp,
            periodic=self.per,
            mse_A={nm: np.round(SA[nm][0] / np.maximum(SA[nm][1], 1), 5).tolist() for nm in SA},
            seconds_select=round(time.time() - t0, 1),
            cand_seconds=dict(getattr(self, "_t", {})),
        )
        return choice

    def __call__(self, Xs, H):
        t0 = time.time()
        Xs = np.asarray(Xs, np.float64)
        H = np.asarray(H, bool)
        if self.choice is None:
            self.select(Xs, H)
        need = {"vae"} | {n for v in self.choice.values() for n in v[1]}
        cd = self.candidates(Xs, H, [n for n in self.names if n in need])
        self.last = dict(cd, fill=cd["vae"])
        out = np.array(cd["vae"], np.float64, copy=True)
        rl = run_lengths(H)
        C = Xs.shape[1]
        for c in range(C):
            hc = H[:, c]
            if not hc.any():
                continue
            bk = np.clip(np.searchsorted((1, 4, 16, 64), rl[:, c], side="right") - 1, 0, 3)
            for b in range(4):
                m = hc & (bk == b)
                if not m.any():
                    continue
                mode, top, w = self.choice.get((c, b), ("best", ["vae"], [1.0]))
                acc = np.zeros(int(m.sum()))
                wsum = np.zeros(int(m.sum()))
                for n, wi in zip(top, w):
                    if n not in cd:
                        continue
                    p = cd[n][m, c]
                    f = np.isfinite(p)
                    acc[f] += wi * p[f]
                    wsum[f] += wi
                    if mode == "best":
                        break
                v = out[m, c]
                ok = wsum > 0
                v[ok] = acc[ok] / wsum[ok]
                out[m, c] = v
        self.calls.append(
            dict(need=sorted(need), hidden=int(H.sum()), seconds=round(time.time() - t0, 2))
        )
        return out

    def summary(self):
        out = dict(self.base_info, **self.sel, calls=self.calls)
        if self.choice is not None:
            cnt, modes = {}, {"best": 0, "top3": 0}
            for mode, top, _ in self.choice.values():
                cnt[top[0]] = cnt.get(top[0], 0) + 1
                modes[mode] += 1
            out.update(
                counts=cnt,
                modes=modes,
                seconds=sum(c["seconds"] for c in self.calls) + self.sel.get("seconds_select", 0),
            )
        return out


def rel_of(art):
    parts = os.path.normpath(art or "").split(os.sep)
    return "/".join(parts[-4:]) if len(parts) > 6 else None


def make_ens(ctx, params, art, models2, kind, dev, subsets, stair, fill_fn, meta, M1):

    from .predict2 import local_predict
    from .fill import stair_set
    from .selfcheck_common import trusted_mask
    from .pullback import judges_path

    cfg = params.get("pullback_ens") if isinstance(params.get("pullback_ens"), dict) else {}
    if fill_fn is None or getattr(fill_fn, "fill_fn", None) is not None:
        fill_fn = lambda Xs, H: fill_predict(models2, Xs, H, dev)
    if kind == "r2x":

        def loc_fn(Xs, M):
            Xin = np.where(M, np.nan, Xs)
            gl = [local_predict(m, Xin, M, dev, subsets) for m in models2]
            return np.where(ctx.fold[:, None] == 0, gl[1], gl[0])

    else:

        def loc_fn(Xs, M):
            return local_predict(models2, np.where(M, np.nan, Xs), M, dev, subsets)

    l3 = None
    jp = judges_path(params, art)
    if jp:
        try:
            d = np.load(jp)
            l3 = d["lfdr_J3"] if "lfdr_J3" in d.files else None
        except Exception:
            l3 = None
    low = np.asarray(ctx.pi, np.float64) < 0.2
    tr = trusted_mask(np.where(ctx.obs, ctx.X_raw, np.nan), ctx.pi, low, l3, M1)
    for nm in (
        cfg.get("register", []) or []
    ):  # "module:function" registrations (S3 / S6 files in this tree)
        mod, fn = nm.split(":")
        import importlib

        importlib.import_module(f"..{mod}", __package__).__dict__[fn](register)
    ens = PullbackEns(
        ctx,
        fill_fn,
        loc_fn,
        stair_set(ctx, stair),
        cfg.get("rel") or rel_of(art),
        tr,
        cands=cfg.get("cands"),
        info=dict(judges_path=jp, trusted=int(tr.sum())),
    )
    meta["pullback_ens"] = dict(ens.base_info)
    return ens
