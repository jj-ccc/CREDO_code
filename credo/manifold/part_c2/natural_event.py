import os
import warnings
import numpy as np

DISC_MAX = 20
TOP5_COVER = 0.95
COMMON = 0.01
STAIR_ZD = 0.30
LAGS = (-8, -4, -2, -1, 0, 1, 2, 4, 8)
SYNC_W = 8
N_PART = 5
VAR_K = 0.90
PERSIST = 8
MAX_POS = 600


def _interp(x):
    x = np.array(x, np.float64, copy=True)
    for c in range(x.shape[1]):
        o = np.isfinite(x[:, c])
        if o.all() or not o.any():
            if not o.any():
                x[:, c] = 0.0
            continue
        t = np.arange(x.shape[0])
        x[~o, c] = np.interp(t[~o], t[o], x[o, c])
    return x


def _runs(m):
    d = np.diff(np.r_[0, np.asarray(m, np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _load(art, name):
    if not art:
        return None
    p = os.path.join(art, name)
    if not os.path.exists(p):
        return None
    try:
        return np.load(p, allow_pickle=False)
    except Exception:
        return None


class NatModel:
    def __init__(self, X_raw, obs=None, art=None, pi=None, fold=None, g_blk=None, rel="", seed_rel=None):
        X = np.asarray(X_raw, np.float64)
        self.T, self.C = X.shape
        o = np.isfinite(X) if obs is None else (np.asarray(obs, bool) & np.isfinite(X))
        self.X = np.where(o, X, np.nan)
        self.obs = o
        self.art = art
        self.rel = rel or ""
        self.evidence = {}
        st = _load(art, "mc_std.npz")
        if st is not None and st["med"].shape[0] == self.C:
            self.med, self.sd = np.asarray(st["med"], float), np.asarray(st["sd"], float)
            self.trusted = np.asarray(st["trusted"], bool) & o
            self.evidence["mc_std"] = True
        else:
            self.med = np.nanmedian(self.X, 0)
            mad = 1.4826 * np.nanmedian(np.abs(self.X - self.med), 0)
            rng = (np.nanpercentile(self.X, 99, 0) - np.nanpercentile(self.X, 1, 0)) / 4.65
            self.sd = np.maximum(np.nan_to_num(mad), np.nan_to_num(rng))
            self.trusted = None
            self.evidence["mc_std"] = False
        self.sd = np.where(self.sd > 0, self.sd, 1.0)
        sr = _load(art, "state_r2s.npz")
        if pi is None and sr is not None and "pi1" in sr.files:
            pi = sr["pi1"]
        if fold is None and sr is not None and "fold" in sr.files:
            fold = sr["fold"]
        if g_blk is None and sr is not None and "g_blk" in sr.files:
            g_blk = sr["g_blk"]  # scaled units of Part C (unused scale: re-standardised below)
        self.evidence["state"] = sr is not None
        self.pi = None if pi is None else np.asarray(pi, float)
        if self.trusted is None:
            self.trusted = o & (self.pi >= 0.9) if self.pi is not None else o.copy()
        self.fold = (np.arange(self.T) // 2048) % 2 if fold is None else np.asarray(fold).astype(int)
        self.g_blk = None if g_blk is None else np.asarray(g_blk, float)
        ml = _load(art, "mc_ml.npz")
        self.V = None
        if ml is not None and "V_d0" in ml.files and ml["V_d0"].shape[0] == self.C:
            V, lam = np.asarray(ml["V_d0"], float), np.asarray(ml["lam_d0"], float)
            self._set_subspace(V, lam)
            self.evidence["mc_ml"] = True
        else:
            self.evidence["mc_ml"] = False
        self.Z = np.clip((self.X - self.med) / self.sd, -50, 50)
        self._Zi = None
        self._prof = None
        self._pred = {}
        self._sync = None
        self._comb = {}
        self.seed_rel = seed_rel or self.rel

    # ---------------------------------------------------------------- subspace
    def _set_subspace(self, V, lam):
        o = np.argsort(-lam)
        lam, V = np.clip(lam[o], 0, None), V[:, o]
        cum = np.cumsum(lam) / max(lam.sum(), 1e-12)
        k = int(np.searchsorted(cum, VAR_K) + 1)
        k = max(1, min(k, V.shape[1]))
        Q, _ = np.linalg.qr(V[:, :k])
        self.V, self.k = Q, k

    def subspace(self):
        if self.V is None:  # fallback: PCA of the standardised trusted rows
            Zi = self.Zi()
            rows = self.trusted.all(1) if self.trusted.all(1).sum() > 10 * self.C else self.obs.all(1)
            Y = np.clip(Zi[rows], -6, 6)
            Y = Y - Y.mean(0)
            lam, V = np.linalg.eigh(np.cov(Y.T) + 1e-9 * np.eye(self.C))
            self._set_subspace(V, lam)
        return self.V, self.k

    def Zi(self):
        if self._Zi is None:
            self._Zi = _interp(np.clip(self.Z, -8, 8))
        return self._Zi

    # ---------------------------------------------------------------- profile
    def profile(self):
        if self._prof is not None:
            return self._prof
        out = []
        for c in range(self.C):
            x = self.X[:, c]
            o = np.isfinite(x)
            v = x[o]
            d = dict(
                kind="continuous",
                n_distinct=0,
                zero_diff=0.0,
                top5_cover=0.0,
                states=None,
                step_scale=0.0,
            )
            if v.size < 16:
                out.append(d)
                continue
            vals, cnt = np.unique(v, return_counts=True)
            frac = cnt / v.size
            pair = o[1:] & o[:-1]
            zd = float(np.mean(np.diff(x)[pair] == 0)) if pair.any() else 0.0
            top5 = float(np.sort(frac)[::-1][:5].sum())
            dd = np.abs(np.diff(x))
            dd = dd[np.isfinite(dd) & (dd > 0)]
            mj = (
                float(np.median(dd) / self.sd[c]) if dd.size else 0.0
            )  # natural step scale: median nonzero step / channel sd
            d.update(n_distinct=int(vals.size), zero_diff=zd, top5_cover=top5, step_scale=mj)
            if vals.size <= DISC_MAX or top5 >= TOP5_COVER:
                com = frac >= COMMON
                st = vals[com]
                d.update(kind="discrete", states=st, frac=frac[com])
                lab = self._label(c, st)
                d.update(self._dwell(lab, len(st)))
            elif zd >= STAIR_ZD:
                d["kind"] = "stair"
            out.append(d)
        self._prof = out
        part = self.partners()
        for c in range(self.C):
            out[c]["partners"] = part[c].tolist()
        return out

    def _label(self, c, st):
        x = self.X[:, c]
        lab = np.full(self.T, -1, np.int64)
        if st is None or len(st) == 0:
            return lab
        tol = 1e-9 * (1.0 + np.abs(st).max())
        o = np.isfinite(x)
        j = np.clip(np.searchsorted(st, x[o]), 0, len(st) - 1)
        j2 = np.clip(j - 1, 0, len(st) - 1)
        jj = np.where(np.abs(st[j2] - x[o]) < np.abs(st[j] - x[o]), j2, j)
        ok = np.abs(st[jj] - x[o]) <= tol
        lab[np.flatnonzero(o)[ok]] = jj[ok]
        return lab

    @staticmethod
    def _dwell(lab, K):
        dw = {k: [] for k in range(K)}
        tr = np.zeros((K, K))
        prev, i, T = -1, 0, lab.size
        chg = np.flatnonzero(np.diff(lab) != 0) + 1
        bounds = np.r_[0, chg, T]
        for a, b in zip(bounds[:-1], bounds[1:]):
            k = int(lab[a])
            if k < 0:
                continue
            dw[k].append(int(b - a))
            if prev >= 0 and prev != k:
                tr[prev, k] += 1
            prev = k
        dq = np.array(
            [np.percentile(dw[k], (50, 90, 99)) if dw[k] else (0, 0, 0) for k in range(K)], float
        )
        trn = tr / np.maximum(tr.sum(1, keepdims=True), 1)
        return dict(
            dwell={k: np.asarray(v, np.int64) for k, v in dw.items()},
            dwell_q=dq,
            trans=trn,
            trans_counts=tr,
        )

    # ---------------------------------------------------------------- co-switching evidence
    def sync_stats(self):
        """per channel: J (T, C) = |first difference| / robust sd of nonzero differences; M = max over +-SYNC_W; Q = empirical
        CDF rank of M (per channel, in [0, 1)); partners by correlation of M ranks (co-switching)."""
        if self._sync is not None:
            return self._sync
        X = _interp(self.X)
        D = np.abs(np.diff(X, axis=0, prepend=X[:1]))
        J = np.zeros_like(D)
        for c in range(self.C):
            nz = D[:, c][D[:, c] > 0]
            s = 1.4826 * np.median(nz) if nz.size > 16 else 1.0
            J[:, c] = D[:, c] / max(s, 1e-12)
        from numpy.lib.stride_tricks import sliding_window_view as swv

        Jp = np.pad(J, ((SYNC_W, SYNC_W), (0, 0)), mode="edge")
        M = swv(Jp, 2 * SYNC_W + 1, axis=0).max(-1)
        Q = np.empty_like(M)
        for c in range(self.C):
            r = np.argsort(np.argsort(M[:, c], kind="stable"), kind="stable")
            Q[:, c] = r / max(self.T, 1)
        sub = np.arange(0, self.T, max(1, self.T // 40000))
        R = np.corrcoef(Q[sub].T)
        R = np.nan_to_num(R)
        np.fill_diagonal(R, -np.inf)
        part = np.argsort(-R, axis=1)[:, :N_PART]
        self._sync = dict(J=J, M=M, Q=Q, R=R, partners=part)
        return self._sync

    def partners(self):
        return self.sync_stats()["partners"]

    # ---------------------------------------------------------------- coherence
    def Zr(self):
        """standardised data, NaN linearly interpolated inside each channel (unclipped at +-50)"""
        if getattr(self, "_Zr", None) is None:
            self._Zr = _interp(self.Z)
        return self._Zr

    def coherence(self, t0, t1, ch=None, col=None, w=8):
        T = self.T
        t0, t1 = int(max(0, t0)), int(min(T, max(t1, t0 + 1)))
        Z = self.Zr()
        a0, b1 = max(0, t0 - w), min(t1, t0 + max(w, 1) * 4)
        pre, post = Z[a0:t0], Z[t0:b1]
        zc = None
        if col is not None:  # seeded copy of channel ch (self-check)
            zc = np.clip(
                (_interp(np.asarray(col, float)[:, None])[:, 0] - self.med[ch]) / self.sd[ch], -50, 50
            )
            pre = pre.copy()
            post = post.copy()
            pre[:, ch] = zc[a0:t0]
            post[:, ch] = zc[t0:b1]
        V, k = self.subspace()
        if pre.shape[0] == 0 or post.shape[0] == 0:
            return dict(
                share=0.0,
                base=float(k) / self.C,
                k=int(k),
                persistence=0,
                persistent=False,
                energy=0.0,
                n_dev=0,
                explain=None,
            )
        a, b = np.median(pre, 0), np.median(post, 0)
        dd = b - a
        en = float(dd @ dd)
        res = dict(
            share=0.0,
            base=float(k) / self.C,
            k=int(k),
            persistence=0,
            persistent=False,
            energy=en,
            n_dev=int(np.sum(np.abs(dd) > 1.0)),
            explain=None,
        )
        if en <= 1e-12:
            return res
        pv = V @ (V.T @ dd)
        res["share"] = float(min(1.0, pv @ pv / en))
        u = dd / np.sqrt(en)  # persistence of the new level along d (projection >= 0.5 |d|)
        seg = Z[t0 : min(T, t0 + 256)]
        if zc is not None:
            seg = seg.copy()
            seg[:, ch] = zc[t0 : min(T, t0 + 256)]
        pr = ((seg - a) @ u) / np.sqrt(en)
        bad = np.flatnonzero(pr < 0.5)
        res["persistence"] = int(bad[0]) if bad.size else int(pr.size)
        res["persistent"] = res["persistence"] >= PERSIST
        if ch is not None and abs(dd[ch]) > 1e-9:
            m = np.ones(self.C, bool)
            m[ch] = False  # channel-out: own jump predicted from the others via the subspace
            if m.sum() >= k:
                cf, *_ = np.linalg.lstsq(V[m], dd[m], rcond=1e-3)
                pred = float(V[ch] @ cf)
                res["explain"] = float(np.clip(1.0 - (dd[ch] - pred) ** 2 / dd[ch] ** 2, -1.0, 1.0))
        return res

    # ---------------------------------------------------------------- features / score
    def features(self, c, s, e, col=None):
        T = self.T
        s, e = int(max(0, s)), int(min(T, max(e, s + 1)))
        sy = self.sync_stats()
        part = sy["partners"][c]
        f = {}
        for nm, b in (("sync_s", s), ("sync_e", e)):
            if b >= T:
                f[nm] = f.get("sync_s", 0.0)
                continue
            q = sy["Q"][b, part]
            f[nm] = float(
                np.mean(-np.log1p(-np.clip(q, 0, 1 - 1e-6)))
            )  # mean -log(1 - rank) (1.0 at a random time)
        co = self.coherence(s, e, ch=c, col=col)
        f["share"] = co["share"]
        f["explain"] = co["explain"] if co["explain"] is not None else 0.0
        f["persist"] = float(min(co["persistence"], 64)) / 64.0
        x = self.X[:, c] if col is None else np.asarray(col, float)
        f.update(self._own(c, s, e, x))
        pf = self.profile()[c]
        if pf["kind"] == "discrete" and pf["states"] is not None and len(pf["states"]) >= 1:
            x = self.X[:, c] if col is None else col
            st = pf["states"]
            seg = x[s:e]
            o = np.isfinite(seg)
            tol = 1e-9 * (1.0 + np.abs(st).max())
            legal = (
                np.array([np.min(np.abs(st - v)) <= tol for v in seg[o]])
                if o.any()
                else np.ones(0, bool)
            )
            f["legal"] = float(legal.mean()) if legal.size else 1.0
            ps = self.predict(c)
            if ps is not None and o.any():
                j = np.searchsorted(st, seg[o]).clip(0, len(st) - 1)
                j2 = (j - 1).clip(0, len(st) - 1)
                jj = np.where(np.abs(st[j2] - seg[o]) < np.abs(st[j] - seg[o]), j2, j)
                p = ps["P"][s:e][o, jj] * legal
                f["agree"] = float(p.mean())
            else:
                f["agree"] = 0.5
        return f

    def _own(self, c, s, e, x):
        """own-channel shape evidence (no value grid): jump quantile at s among the channel's nonzero steps, zero-diff share
        inside, local switching rate outside, return ratio (end level vs start level relative to the onset jump)
        """
        T = self.T
        sy = self.sync_stats()
        if "nzs" not in sy:
            sy["nzs"] = []
            for j in range(self.C):
                dj = np.abs(np.diff(self.X[:, j]))
                sy["nzs"].append(np.sort(dj[np.isfinite(dj) & (dj > 0)]))
        nz = sy["nzs"][c]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pre = np.nanmedian(x[max(0, s - 4) : s]) if s > 0 else np.nan
            on = np.nanmedian(x[s : min(e, s + 4)])
            post = np.nanmedian(x[e : min(T, e + 4)]) if e < T else np.nan
            js = abs(on - pre) if np.isfinite(on) and np.isfinite(pre) else np.nan
            ret = abs(post - pre) / js if np.isfinite(js) and js > 0 and np.isfinite(post) else 1.0
            ins = np.diff(x[s:e])
            ins = ins[np.isfinite(ins)]
            lo, hi = x[max(0, s - 64) : s], x[e : min(T, e + 64)]
            dl = np.r_[np.diff(lo), np.diff(hi)]
            dl = dl[np.isfinite(dl)]
        jq = float(np.searchsorted(nz, js) / max(nz.size, 1)) if np.isfinite(js) and nz.size else 0.5
        return dict(
            jq=jq,
            plateau=float(np.mean(ins == 0)) if ins.size else 1.0,
            rate=float(np.mean(dl != 0)) if dl.size else 0.5,
            ret=float(min(ret, 3.0)),
        )

    FEAT = ("sync_s", "sync_e", "share", "explain", "persist", "jq", "plateau", "rate", "ret")

    def _pos_neg(self, c, rng):
        """self-check samples of channel c: positives = the channel's own switches from ALL data (segments between consecutive
        jumps > 3 robust sd of its nonzero steps, <= 512 long; natural 1-sample excursions included), negatives = seeded
        level / spike / ramp / stuck faults (selfcheck_common seeder on the trusted mask)"""
        from .selfcheck_common import plan, batches, apply

        keys = self.FEAT + (("legal", "agree") if self.profile()[c]["kind"] == "discrete" else ())
        P, N = [], []
        x = self.X[:, c]
        dx = np.abs(np.diff(x))
        nz = dx[np.isfinite(dx) & (dx > 0)]
        if nz.size >= 16:
            thr = 3.0 * 1.4826 * np.median(nz)
            jt = np.flatnonzero(np.nan_to_num(dx, nan=0.0) > thr) + 1
            if jt.size >= 2:
                ss, ee = jt[:-1], jt[1:]
                keep = (ee - ss) <= 512
                ss, ee = ss[keep], ee[keep]
                if ss.size > MAX_POS:
                    i = np.sort(rng.choice(ss.size, MAX_POS, replace=False))
                    ss, ee = ss[i], ee[i]
                for a, b in zip(ss.tolist(), ee.tolist()):
                    f = self.features(c, a, b)
                    P.append([f.get(k, 0.0) for k in keys])
        Xf = np.where(self.obs, self.X, np.nan)
        for kd in ("level", "spike", "ramp", "stuck"):
            Fl = plan(Xf, self.trusted, kd, self.seed_rel, channels=[c])
            for bt in batches(Fl):
                xf, _ = apply(Xf, bt, self.seed_rel)
                for fl in bt:
                    f = self.features(fl.c, fl.s, fl.e, col=xf[:, fl.c])
                    N.append([f.get(k, 0.0) for k in keys])
        return (
            keys,
            np.asarray(P, float).reshape(-1, len(keys)),
            np.asarray(N, float).reshape(-1, len(keys)),
        )

    def _combo(self, c):
        """per-channel logistic combination (self-check); channels with < 30 positives / 20 negatives pool the channels of
        the same kind"""
        if c in self._comb:
            return self._comb[c]
        from sklearn.linear_model import LogisticRegression

        rng = np.random.default_rng(12345 + c)
        if not hasattr(self, "_pn"):
            self._pn = {}
        if c not in self._pn:
            self._pn[c] = self._pos_neg(c, rng)
        keys, P, N = self._pn[c]
        src = "channel"
        if P.shape[0] < 30 or N.shape[0] < 20:
            kind = self.profile()[c]["kind"]
            pool = [j for j in range(self.C) if self.profile()[j]["kind"] == kind and j != c][:8]
            Ps, Ns = [P], [N]
            for j in pool:
                if j not in self._pn:
                    self._pn[j] = self._pos_neg(j, np.random.default_rng(12345 + j))
                if self._pn[j][0] == keys:
                    Ps.append(self._pn[j][1])
                    Ns.append(self._pn[j][2])
            P, N = np.concatenate(Ps), np.concatenate(Ns)
            src = "pooled"
        if P.shape[0] < 10 or N.shape[0] < 10:
            self._comb[c] = None
            return None
        F = np.concatenate([P, N])
        y = np.r_[np.ones(len(P), int), np.zeros(len(N), int)]
        mu, sg = F.mean(0), F.std(0) + 1e-9
        lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500).fit((F - mu) / sg, y)
        self._comb[c] = dict(
            keys=keys,
            mu=mu,
            sg=sg,
            lr=lr,
            n_pos=int(len(P)),
            n_neg=int(len(N)),
            src=src,
            acc=float(lr.score((F - mu) / sg, y)),
        )
        return self._comb[c]

    def score(self, c, s, e):
        cb = self._combo(c)
        f = self.features(c, s, e)
        if cb is None:  # rule fallback: co-switching and coherent
            return float(
                np.clip(0.5 * (f["sync_s"] / 3.0) + 0.5 * f["share"] * (f["persist"] > 0.12), 0, 1)
            )
        v = (np.array([f.get(k, 0.0) for k in cb["keys"]]) - cb["mu"]) / cb["sg"]
        return float(cb["lr"].predict_proba(v[None])[0, 1])

    def _design(self, c, extra=None):
        Zi = self.Zi()
        cols = [j for j in range(self.C) if j != c]
        base = Zi[:, cols]
        if extra is not None:
            base = np.concatenate([base, extra[:, None]], 1)
        T = self.T
        idx = np.arange(T)
        out = [base[np.clip(idx + l, 0, T - 1)] for l in LAGS]
        return np.concatenate(out, 1).astype(np.float32)

    def predict(self, c):
        if c in self._pred:
            return self._pred[c]
        pf = self.profile()[c]
        if pf["kind"] != "discrete" or pf["states"] is None or len(pf["states"]) < 2:
            self._pred[c] = None
            return None
        from sklearn.linear_model import LogisticRegression

        st = pf["states"]
        K = len(st)
        lab = self._label(c, st)
        trn = (lab >= 0) & self.trusted[:, c]
        cands = {"mlr": None}
        if self.g_blk is not None and self.g_blk.shape == (self.T, self.C):
            g = self.g_blk[:, c]
            g = (g - np.nanmedian(g)) / (1.4826 * np.nanmedian(np.abs(g - np.nanmedian(g))) + 1e-9)
            cands["mlr_vae"] = np.clip(np.nan_to_num(g), -8, 8)
        rng = np.random.default_rng(777 + c)
        res = {}
        for nm, ex in cands.items():
            A = self._design(c, ex)
            P = np.zeros((self.T, K), np.float32)
            accs = []
            for f in (0, 1):
                tr_i = np.flatnonzero(trn & (self.fold != f))
                te = self.fold == f
                if tr_i.size < 50 or len(np.unique(lab[tr_i])) < 2:
                    P[te] = np.bincount(lab[lab >= 0], minlength=K) / max((lab >= 0).sum(), 1)
                    continue
                if tr_i.size > 30000:
                    tr_i = np.sort(rng.choice(tr_i, 30000, replace=False))
                m = LogisticRegression(C=0.5, max_iter=300).fit(A[tr_i], lab[tr_i])
                pp = np.zeros((int(te.sum()), K), np.float32)
                pp[:, m.classes_] = m.predict_proba(A[te])
                P[te] = pp
                ev = te & (lab >= 0) & self.trusted[:, c]
                if ev.any():
                    accs.append(float(np.mean(P[ev].argmax(1) == lab[ev])))
            res[nm] = (P, float(np.mean(accs)) if accs else 0.0)
        best = max(res, key=lambda k: res[k][1])
        P = res[best][0]
        pred = P.argmax(1)
        maj = float(np.max(np.bincount(lab[lab >= 0], minlength=K)) / max((lab >= 0).sum(), 1))
        out = dict(
            states=st,
            P=P,
            pred=pred,
            value=st[pred],
            conf=P.max(1),
            model=best,
            acc={k: v[1] for k, v in res.items()},
            majority=maj,
            labels=lab,
        )
        self._pred[c] = out
        return out


# -------------------------------------------------------------------- module API
_CACHE = {}


def get_model(cell, **kw):
    if isinstance(cell, NatModel):
        return cell
    m = getattr(cell, "_v48_nat", None) if not isinstance(cell, (dict, np.ndarray)) else None
    if m is not None:
        return m
    if isinstance(cell, np.ndarray):
        key = (id(cell), cell.shape)
        if key not in _CACHE:
            _CACHE.clear()
            _CACHE[key] = NatModel(cell, **kw)
        return _CACHE[key]
    if isinstance(cell, dict):
        key = id(cell)
        if key not in _CACHE:
            _CACHE.clear()
            d = dict(cell)
            X = d.pop("X_raw", None)
            X = d.pop("x", None) if X is None else X
            _CACHE[key] = NatModel(
                X,
                **{
                    k: v
                    for k, v in d.items()
                    if k in ("obs", "art", "pi", "fold", "g_blk", "rel", "seed_rel")
                },
                **kw
            )
        return _CACHE[key]
    art = kw.pop("art", None) or os.environ.get("CREDO_ARTIFACTS")
    m = NatModel(
        cell.X_raw,
        obs=cell.obs,
        art=art,
        pi=kw.pop("pi", getattr(cell, "pi", None)),
        fold=getattr(cell, "fold", None),
        rel=getattr(cell, "run_id", ""),
        **kw
    )
    try:
        setattr(cell, "_v48_nat", m)
    except Exception:
        pass
    return m


def channel_profile(cell):
    return get_model(cell).profile()


def natural_features(cell, ch, s, e):
    return get_model(cell).features(int(ch), int(s), int(e))


def natural_score(cell, ch, s, e):
    return get_model(cell).score(int(ch), int(s), int(e))


def _cse(sg):
    if isinstance(sg, dict):
        return int(sg["c"]), int(sg["s"]), int(sg["e"])
    return int(sg.c), int(sg.s), int(sg.e)


def natural_scores(cell, segs):
    m = get_model(cell)
    return np.array([m.score(*_cse(sg)) for sg in segs], np.float64)


def row_coherence(cell, t0, t1, ch=None):
    return get_model(cell).coherence(int(t0), int(t1), ch=ch)


def predicted_state(cell, ch):
    return get_model(cell).predict(int(ch))


def sys_count(cell, k_sd=6.0, w=1):

    m = get_model(cell)
    key = ("sys", float(k_sd), int(w))
    if key not in m.__dict__.setdefault("_sysc", {}):
        J = m.sync_stats()["J"] > k_sd
        Jw = J.copy()
        for l in range(1, int(w) + 1):  # +-w steps
            Jw[l:] |= J[:-l]
            Jw[:-l] |= J[l:]
        m._sysc[key] = (Jw.sum(1).astype(np.int32), Jw)
    return m._sysc[key]


def veto_mask(
    cell,
    segs,
    theta=0.0,
    g=0.2,
    types=("level", "spike", "gain"),
    kinds=("discrete", "stair"),
    cand=None,
    sys_k=None,
    sys_sd=6.0,
    sys_share=None,
    sys_w=1,
    ml_z=None,
    ml_kinds=("continuous",),
):

    m = get_model(cell)
    pf = m.profile()
    out = np.zeros(len(segs), bool)
    n_sys, Jw = sys_count(m, sys_sd, sys_w) if sys_k else (None, None)
    mlz = None
    if ml_z:  # cross-channel explanation: M-L channel-out LOO z (never sees ch)
        if not hasattr(m, "_mlz"):
            ml = _load(m.art, "mc_ml.npz")
            m._mlz = (
                np.asarray(ml["z"], float)
                if ml is not None and "z" in ml.files and ml["z"].shape == (m.T, m.C)
                else None
            )
            m.evidence["ml_z"] = m._mlz is not None
        mlz = m._mlz
    for i, sg in enumerate(segs):
        if cand is not None and not cand[i]:
            continue
        typ = sg.get("type") if isinstance(sg, dict) else getattr(sg, "type", None)
        c, s, e = _cse(sg)
        if c < 0 or (types and typ not in types):
            continue
        if n_sys is not None:  # system-wide switch at the onset (any channel kind)
            s_ = min(max(s, 0), m.T - 1)
            if n_sys[s_] - int(Jw[s_, c]) >= int(sys_k) and (
                sys_share is None or m.coherence(s, e, ch=c)["share"] >= float(sys_share)
            ):
                out[i] = True
                continue
        if (
            mlz is not None and pf[c]["kind"] in ml_kinds
        ):  # the other channels explain the segment: natural, not an error
            zz = np.abs(mlz[max(s, 0) : max(e, s + 1), c])
            zz = zz[np.isfinite(zz)]
            if zz.size and float(zz.mean()) < float(ml_z):
                out[i] = True
                continue
        if pf[c]["kind"] not in kinds or pf[c].get("step_scale", 0.0) < g:
            continue
        out[i] = True if theta <= 0 else (m.score(c, s, e) >= float(theta))
    return out


def guard(cell, segs, theta=0.0, g=0.2, kinds=("discrete", "stair"), types=None, sys_k=None):
    """B / C / D guard: True where the segment must not be written back (natural event; see veto_mask; types=None: any type;
    sys_k: also any channel whose onset coincides with >= sys_k other channels switching)."""
    return veto_mask(cell, segs, theta=theta, g=g, types=types, kinds=kinds, sys_k=sys_k)


class _Veto:
    """per clean_v2 call: veto decisions cached by (c, s, e, type) across rounds"""

    def __init__(self, cfg, ctx, art):
        self.cfg = dict(theta=0.0, g=0.2, types=["level", "spike", "gain"], kinds=["discrete", "stair"])
        self.cfg.update(cfg if isinstance(cfg, dict) else {})
        self.m = get_model(ctx, art=art or os.environ.get("CREDO_ARTIFACTS"))
        self.cache, self.n_seen, self.vetoed = {}, 0, set()

    def apply(self, segs, acc):
        acc = np.array(acc, bool, copy=True)
        idx = [i for i in np.flatnonzero(acc)]
        todo = [i for i in idx if (segs[i].c, segs[i].s, segs[i].e, segs[i].type) not in self.cache]
        if todo:
            vm = veto_mask(
                self.m,
                [segs[i] for i in todo],
                theta=float(self.cfg["theta"]),
                g=float(self.cfg["g"]),
                types=tuple(self.cfg["types"]),
                kinds=tuple(self.cfg["kinds"]),
                sys_k=self.cfg.get("sys_k"),
                sys_sd=float(self.cfg.get("sys_sd", 6.0)),
                sys_share=self.cfg.get("sys_share"),
                sys_w=int(self.cfg.get("sys_w", 1)),
                ml_z=self.cfg.get("ml_z"),
                ml_kinds=tuple(self.cfg.get("ml_kinds", ("continuous",))),
            )
            for i, v in zip(todo, vm):
                self.cache[(segs[i].c, segs[i].s, segs[i].e, segs[i].type)] = bool(v)
        for i in idx:
            k = (segs[i].c, segs[i].s, segs[i].e, segs[i].type)
            if self.cache[k]:
                acc[i] = False
                self.vetoed.add(k)
        return acc

    def rows(self, rsg, rp):
        """drop the per-channel row write-backs (fusion.row_segments, type 'spike', params row) on gated channels"""
        if not rsg:
            return rsg, rp
        vm = veto_mask(
            self.m,
            rsg,
            theta=float(self.cfg["theta"]),
            g=float(self.cfg["g"]),
            types=None,
            kinds=tuple(self.cfg["kinds"]),
        )
        self.n_row_vetoed = int(vm.sum()) + getattr(self, "n_row_vetoed", 0)
        keep = ~vm
        return [sg for sg, k in zip(rsg, keep) if k], np.asarray(rp)[keep]

    def info(self):
        pf = self.m.profile()
        return dict(
            cfg=self.cfg,
            evidence=self.m.evidence,
            n_vetoed=len(self.vetoed),
            n_row_vetoed=getattr(self, "n_row_vetoed", 0),
            vetoed_cells=int(sum(k[2] - k[1] for k in self.vetoed)),
            stair=[c for c in range(self.m.C) if pf[c]["kind"] == "stair"],
            discrete=[c for c in range(self.m.C) if pf[c]["kind"] == "discrete"],
            gated=[
                c
                for c in range(self.m.C)
                if pf[c]["kind"] in self.cfg["kinds"] and pf[c]["step_scale"] >= float(self.cfg["g"])
            ],
        )


def nat_veto_setup(cfg, ctx, art):
    return _Veto(cfg, ctx, art)


# -------------------------------------------------------------------- use (3): stuck on discrete / stair channels
def _const_runs(x, min_len):
    """maximal runs of exactly equal observed values (NaN inside a run allowed when the value resumes unchanged)"""
    T = x.size
    o = np.isfinite(x)
    idx = np.flatnonzero(o)
    if idx.size < 2:
        return []
    v = x[idx]
    brk = np.flatnonzero(v[1:] != v[:-1]) + 1
    st = np.r_[0, brk]
    en = np.r_[brk, idx.size]
    out = []
    for a, b in zip(st.tolist(), en.tolist()):
        s, e = int(idx[a]), int(idx[b - 1]) + 1
        if e - s >= min_len:
            out.append((s, e))
    return out


def stuck_candidates(cell, cfg=None):

    cfg = dict(
        dict(min_len=8, k_sd=3.0, null_exp=0.5, kinds=("discrete", "stair"), min_m=8, sub=0.2),
        **(cfg or {})
    )
    m = get_model(cell)
    pf = m.profile()
    ml = _load(m.art, "mc_ml.npz")
    pred_all = (
        np.asarray(ml["pred"], float)
        if ml is not None and "pred" in ml.files and ml["pred"].shape == (m.T, m.C)
        else None
    )
    m.evidence["stuck_pred"] = "mc_ml" if pred_all is not None else "none"
    out = []
    info = {}
    for c in range(m.C):
        if pf[c]["kind"] not in cfg["kinds"]:
            continue
        x = m.X[:, c]
        if pf[c]["kind"] == "discrete" and pf[c]["states"] is not None and len(pf[c]["states"]) >= 2:
            ps = m.predict(c)
            if ps is None or max(ps["acc"].values()) < ps["majority"] + cfg.get("disc_margin", 0.05):
                continue  # predictor no better than the majority state: skip
            g = ps["value"].astype(float)
            sr = 0.0  # a state mismatch is an inconsistency
        elif pred_all is not None:
            g = pred_all[:, c]
            r = x - g
            r = r[np.isfinite(r)]
            if r.size < 64:
                continue
            sr = 1.4826 * np.median(np.abs(r - np.median(r)))
            if not sr > 0:
                continue
        else:
            continue
        runs = _const_runs(x, int(cfg["min_len"]))
        if not runs:
            continue
        stats = []
        for a, b in runs:
            d = g[a:b] - x[a]
            d0 = np.nanmedian(d[: min(8, b - a)]) if pf[c]["kind"] != "discrete" else 0.0
            bad = np.abs(d - d0) > (cfg["k_sd"] * sr if sr > 0 else 1e-12 + 1e-9 * abs(x[a]))
            bad &= np.isfinite(d)
            if not bad.any():
                stats.append((0, a, b, d0, a))
                continue
            # longest stretch of inconsistency inside the run; its start
            dd = np.diff(np.r_[0, bad.astype(np.int8), 0])
            s0 = np.flatnonzero(dd == 1)
            e0 = np.flatnonzero(dd == -1)
            j = int(np.argmax(e0 - s0))
            st_ = int(e0[j] - s0[j])
            if (
                cfg.get("catch_up") is not None and b < m.T
            ):  # the exit jump must catch up with the predicted gap
                nxt = x[b : min(m.T, b + 4)]
                nxt = nxt[np.isfinite(nxt)]
                gap = np.nanmedian(d[max(0, b - a - 4) :]) - d0
                if nxt.size and abs(gap) > 0:
                    cu = abs((nxt[0] - x[a]) - gap) / abs(gap)
                    if cu > float(cfg["catch_up"]):
                        st_ = 0
            stats.append((st_, a, b, d0, a + int(s0[j])))
        L = np.array([s[0] for s in stats], float)
        pos = L[L > 0]
        if (
            pos.size >= 8 and cfg.get("tail") == "pareto"
        ):  # tail-extrapolated Pareto null (Hill index over the top half)
            q50 = float(np.percentile(pos, 50))
            top = pos[pos >= q50]
            alpha = 1.0 / max(np.mean(np.log(top / max(q50, 1.0))), 1e-3)
            p_hi = top.size / max(len(stats), 1)
            # N * p_hi * (m / q50)^-alpha <= null_exp
            mm = q50 * max(len(stats) * p_hi / cfg["null_exp"], 1.0) ** (1.0 / alpha)
        elif pos.size >= 8:  # tail-extrapolated exponential null
            q25, q75 = np.percentile(pos, [25, 75])
            body = pos[(pos >= q25) & (pos <= q75)]
            lam = 1.0 / max(np.mean(body - q25), 1.0) if body.size else 1.0
            p_hi = np.mean(pos >= q25) * pos.size / max(len(stats), 1)
            # expected null count above m: N * p_hi * exp(-lam (m - q25)) <= null_exp
            mm = q25 + np.log(max(len(stats) * p_hi / cfg["null_exp"], 1.0)) / lam
        else:
            mm = np.inf if pos.size == 0 else max(pos.max() + 1, cfg["min_m"])
        mm = max(float(mm), float(cfg["min_m"]))
        info[c] = dict(n_runs=len(stats), m=mm, n_pos=int(pos.size))
        if cfg.get("verify") and np.isfinite(
            mm
        ):  # self-verifiability on seeded stuck windows (>= 64 long)
            from .selfcheck_common import plan

            Fl = [
                f
                for f in plan(np.where(m.obs, m.X, np.nan), m.trusted, "stuck", m.seed_rel, channels=[c])
                if f.e - f.s >= 64
            ]
            sv = []
            for fl in Fl:
                d = g[fl.s : fl.e] - x[fl.s]
                d0 = np.nanmedian(d[:8]) if pf[c]["kind"] != "discrete" else 0.0
                bad = (
                    np.abs(d - d0) > (cfg["k_sd"] * sr if sr > 0 else 1e-12 + 1e-9 * abs(x[fl.s]))
                ) & np.isfinite(d)
                if bad.any():
                    dd = np.diff(np.r_[0, bad.astype(np.int8), 0])
                    s0 = np.flatnonzero(dd == 1)
                    e0 = np.flatnonzero(dd == -1)
                    sv.append(int(np.max(e0 - s0)))
                else:
                    sv.append(0)
            nat_q = float(np.percentile(L, 100 * float(cfg["verify"]))) if L.size else 0.0
            frac = float(np.mean(np.array(sv) > max(nat_q, mm - 1))) if sv else 0.0
            info[c].update(verify_frac=frac, n_seed=len(sv), nat_q=nat_q)
            if frac < float(cfg.get("verify_frac", 0.8)):
                continue
        for st, a, b, d0, s_inc in stats:
            if st >= mm:
                vals = (g[s_inc:b] - d0) if pf[c]["kind"] != "discrete" else g[s_inc:b]
                out.append(
                    dict(
                        c=c,
                        s=int(s_inc),
                        e=int(b),
                        run=(int(a), int(b)),
                        stat=int(st),
                        m=float(mm),
                        values=vals,
                    )
                )
    m.stuck_info = info
    return out


def plateau_consistency(cell, ch, s, e, k_sd=3.0):
    """guard for stuck operators (S6 / D): does the cross-channel M-L prediction (channel-out LOO, never sees ch) stay with a
    constant run [s, e)?  -> dict(stat = longest stretch where |pred - x_s - d0| > k_sd robust residual sd, frac = share of
    such steps, ok = prediction available).  Natural plateau: small stat / frac (the other channels agree it is flat).
    """
    m = get_model(cell)
    if not hasattr(m, "_mlpred"):
        ml = _load(m.art, "mc_ml.npz")
        m._mlpred = (
            np.asarray(ml["pred"], float)
            if ml is not None and "pred" in ml.files and ml["pred"].shape == (m.T, m.C)
            else None
        )
        m._mlsr = {}
    if m._mlpred is None:
        return dict(stat=None, frac=None, ok=False)
    c, s, e = int(ch), int(s), int(e)
    g = m._mlpred[:, c]
    if c not in m._mlsr:
        r = m.X[:, c] - g
        r = r[np.isfinite(r)]
        m._mlsr[c] = 1.4826 * np.median(np.abs(r - np.median(r))) if r.size > 64 else np.nan
    sr = m._mlsr[c]
    xs = m.X[s:e, c]
    xs = xs[np.isfinite(xs)]
    if not (sr > 0) or xs.size == 0:
        return dict(stat=None, frac=None, ok=False)
    d = g[s:e] - xs[0]
    d0 = np.nanmedian(d[: min(8, e - s)])
    bad = (np.abs(d - d0) > k_sd * sr) & np.isfinite(d)
    if not bad.any():
        return dict(stat=0, frac=0.0, ok=True)
    dd = np.diff(np.r_[0, bad.astype(np.int8), 0])
    s0 = np.flatnonzero(dd == 1)
    e0 = np.flatnonzero(dd == -1)
    return dict(stat=int(np.max(e0 - s0)), frac=float(bad.mean()), ok=True)
