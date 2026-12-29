import os
import numpy as np

BUCKETS = ((1, 3), (4, 15), (16, 63), (64, 256))
BNAMES = ("1-3", "4-15", "16-63", ">=64")
D_GRID = (0, 4, 16)
K_GRID = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
ACF_MIN = 0.3


def bucket_of(L):
    for i, (lo, hi) in enumerate(BUCKETS):
        if L <= hi:
            return i
    return 3


def lin_fill(Z, vis):
    """linear interpolation of the non-visible cells per channel (edge hold); all-hidden channel -> 0"""
    Y = np.array(Z, np.float64, copy=True)
    T = Y.shape[0]
    t = np.arange(T)
    for c in range(Y.shape[1]):
        v = vis[:, c] & np.isfinite(Y[:, c])
        if not v.any():
            Y[:, c] = 0.0
        elif not v.all():
            Y[~v, c] = np.interp(t[~v], t[v], Y[v, c])
    return Y


CLIP = 8.0


def standardize(X, ok, obs=None):
    """median of the ok cells; scale = max(1.4826 MAD of ok cells, (P99 - P1) / 4.65 of all observed cells): a channel whose
    trusted part is (almost) constant does not get a tiny scale that lets it dominate the fit"""
    C = X.shape[1]
    med, sd = np.zeros(C), np.ones(C)
    for c in range(C):
        v = X[ok[:, c] & np.isfinite(X[:, c]), c]
        va = X[np.isfinite(X[:, c]), c] if obs is None else X[obs[:, c] & np.isfinite(X[:, c]), c]
        if v.size < 8:
            v = va
        if v.size < 8:
            continue
        med[c] = np.median(v)
        s1 = 1.4826 * np.median(np.abs(v - med[c]))
        p99, p1 = np.percentile(va, [99, 1])
        s = max(s1, (p99 - p1) / 4.65)
        sd[c] = s if s > 1e-9 * max(1.0, abs(med[c])) else max(1.0, abs(med[c]))
    return med, sd


def masked_rpca(D, Om, lam=None, tol=1e-5, max_iter=60):
    """inexact ALM robust PCA with an observation mask (unobserved entries unconstrained). D (n, m). Returns L, S."""
    n, m = D.shape
    D = np.where(Om, D, 0.0)
    lam = 1.0 / np.sqrt(max(n, m)) if lam is None else lam
    nrm = np.linalg.norm(D, 2) if min(n, m) < 2000 else np.sqrt((D**2).sum())
    mu = 1.25 / max(nrm, 1e-9)
    rho = 1.5
    Y = np.zeros_like(D)
    S = np.zeros_like(D)
    L = np.zeros_like(D)
    dn = max(np.linalg.norm(D), 1e-9)
    for _ in range(max_iter):
        U, sv, Vt = np.linalg.svd(D - S + Y / mu, full_matrices=False)
        sv = np.maximum(sv - 1.0 / mu, 0.0)
        r = int((sv > 0).sum())
        L = (U[:, :r] * sv[:r]) @ Vt[:r]
        Zs = D - L + Y / mu
        S = np.where(Om, np.sign(Zs) * np.maximum(np.abs(Zs) - lam / mu, 0.0), Zs)
        R = np.where(Om, D - L - S, 0.0)
        Y += mu * R
        mu = min(mu * rho, 1e7)
        if np.linalg.norm(R) / dn < tol:
            break
    return L, S


def _windows(Z, w, idx):
    """(len(idx), w*C) embedded rows of window starts idx"""
    return np.concatenate([Z[idx + j] for j in range(w)], axis=1)


class LinModel:
    """M-L PPCA model on the delay-embedded standardised matrix (see module docstring)"""

    def __init__(self, Z, fit_ok, d, n_sub=12000, seed=0, kmax=64):
        T, C = Z.shape
        self.d, self.w, self.C = int(d), max(int(d), 1), C
        w = self.w
        Tw = T - w + 1
        rng = np.random.default_rng(seed)
        idx = np.arange(Tw) if Tw <= n_sub else np.sort(rng.choice(Tw, n_sub, replace=False))
        Zf = lin_fill(np.clip(Z, -CLIP, CLIP), fit_ok)
        D = _windows(Zf, w, idx)
        Om = _windows(fit_ok, w, idx)
        L, S = masked_rpca(D, Om)
        Dc = np.where(Om, D - S, L)  # observed entries without the sparse part; unobserved -> low-rank
        self.mu = Dc.mean(0)
        cov = np.cov((Dc - self.mu).T) if Dc.shape[1] > 1 else np.atleast_2d(np.var(Dc))
        lam, V = np.linalg.eigh(cov)
        o = np.argsort(lam)[::-1]
        self.lam, self.V = np.maximum(lam[o], 0.0), V[:, o]
        self.m = D.shape[1]
        self.kmax = int(min(kmax, self.m - 1 if self.m > 1 else 1))
        self.sparse_share = float((np.abs(S[Om]) > 1e-9).mean()) if Om.any() else 0.0

    def ks(self):
        return [k for k in K_GRID if k <= self.kmax] or [1]

    def W(self, k):
        k = int(min(k, self.kmax))
        rest = self.lam[k:]
        s2 = max(float(rest.mean()) if rest.size else 1e-3, 1e-3, 1e-3 * float(self.lam.mean()))
        Wk = self.V[:, :k] * np.sqrt(np.maximum(self.lam[:k] - s2, 1e-6))
        return Wk, s2

    # ---- helpers on the full series
    def _scores_raw(self, Zf, Wk):
        """sum_j (Z[j:j+Tw] - mu_j) @ W_j -> (Tw, k)"""
        w, C = self.w, self.C
        Tw = Zf.shape[0] - w + 1
        P = np.zeros((Tw, Wk.shape[1]))
        for j in range(w):
            P += (Zf[j : j + Tw] - self.mu[j * C : (j + 1) * C]) @ Wk[j * C : (j + 1) * C]
        return P

    def _diag(self, Sc, Wk, T):
        w, C = self.w, self.C
        Tw = T - w + 1
        out = np.zeros((T, C))
        cnt = np.zeros((T, 1))
        for j in range(w):
            out[j : j + Tw] += Sc @ Wk[j * C : (j + 1) * C].T + self.mu[j * C : (j + 1) * C]
            cnt[j : j + Tw] += 1
        return out / cnt

    def fill(self, Z, vis, k, n_it=25):
        """pullback: cells not in vis replaced by the EM / PPCA projection; vis cells returned unchanged"""
        Wk, s2 = self.W(k)
        Zf = lin_fill(np.clip(Z, -CLIP, CLIP), vis)
        hid = ~vis
        if not hid.any():
            return np.where(vis, Z, Zf)
        Ainv = np.linalg.inv(Wk.T @ Wk + s2 * np.eye(Wk.shape[1]))
        for _ in range(n_it):
            Sc = self._scores_raw(Zf, Wk) @ Ainv
            R = self._diag(Sc, Wk, Zf.shape[0])
            Zf[hid] = R[hid]
        return np.where(vis, Z, Zf)

    def loo(self, Z, vis, k, channels=None):
        """channel-out leave-one-out predictions (T, C) (NaN for channels not listed)"""
        T, C = Z.shape
        w = self.w
        Tw = T - w + 1
        Wk, s2 = self.W(k)
        kk = Wk.shape[1]
        Zf = lin_fill(np.clip(Z, -CLIP, CLIP), vis)
        P = self._scores_raw(Zf, Wk)
        G = Wk.T @ Wk
        out = np.full((T, C), np.nan)
        for c in range(C) if channels is None else channels:
            rows = [j * C + c for j in range(w)]
            Wh = Wk[rows]  # (w, k)
            Ph = np.zeros((Tw, kk))
            for j in range(w):
                Ph += np.outer(Zf[j : j + Tw, c] - self.mu[rows[j]], Wh[j])
            Ainv = np.linalg.inv(G - Wh.T @ Wh + s2 * np.eye(kk))
            Sc = (P - Ph) @ Ainv
            acc = np.zeros(T)
            cnt = np.zeros(T)
            for j in range(w):
                acc[j : j + Tw] += Sc @ Wh[j] + self.mu[rows[j]]
                cnt[j : j + Tw] += 1
            out[:, c] = acc / cnt
        return out


# ------------------------------------------------------------------------------------------------- M-P periodic
def acf_period(z, vis, pmin=4, pmax_frac=4):
    """main period P and ACF strength of one standardised channel (hidden cells interpolated); (0, 0) if none"""
    T = z.shape[0]
    x = lin_fill(z[:, None], vis[:, None])[:, 0]
    x = x - x.mean()
    if not np.any(x):
        return 0, 0.0
    n = 1 << int(np.ceil(np.log2(2 * T)))
    f = np.fft.rfft(x, n)
    r = np.fft.irfft(f * np.conj(f), n)[:T]
    r = r / r[0]
    pmax = T // pmax_frac
    if pmax <= pmin + 2:
        return 0, 0.0
    neg = np.flatnonzero(r[1:pmax] < 0)
    if not neg.size:
        return 0, 0.0
    lo = max(pmin, int(neg[0]) + 1)
    if lo >= pmax:
        return 0, 0.0
    P = lo + int(np.argmax(r[lo:pmax]))
    return int(P), float(r[P])


class PerModel:
    """M-P for one channel: aligned cycles + template + masked RPCA / PPCA on the template-centred cycles"""

    def __init__(self, z, ok, P, seed=0):
        self.P = int(P)
        T = z.shape[0]
        P = self.P
        zf = lin_fill(np.clip(z, -CLIP, CLIP)[:, None], ok[:, None])[:, 0]
        mx = max(1, P // 10)
        starts = list(range(0, T - P + 1, P))
        tmpl = np.nanmedian(np.stack([np.where(ok[s : s + P], z[s : s + P], np.nan) for s in starts]), 0)
        tmpl = np.where(np.isfinite(tmpl), tmpl, 0.0)
        for _ in range(2):
            starts = []
            s = int(self._best(zf, tmpl, 0, mx, T))
            while s is not None and s + P <= T:
                starts.append(s)
                nxt = s + P
                if nxt + P - mx > T:
                    break
                s = self._best(zf, tmpl, nxt, mx, T)
            cyc = np.stack([np.where(ok[s : s + P], z[s : s + P], np.nan) for s in starts])
            t2 = np.nanmedian(cyc, 0)
            tmpl = np.where(np.isfinite(t2), t2, tmpl)
        self.starts = np.array(starts, np.int64)
        self.tmpl = tmpl
        D = np.stack([zf[s : s + P] for s in starts]) - tmpl
        Om = np.stack([ok[s : s + P] for s in starts])
        L, S = masked_rpca(D, Om)
        Dc = np.where(Om, D - S, L)
        self.mu = Dc.mean(0)
        if Dc.shape[0] > P:
            cov = np.cov((Dc - self.mu).T)
            lam, V = np.linalg.eigh(cov)
            o = np.argsort(lam)[::-1]
            lam, V = lam[o], V[:, o]
        else:  # fewer cycles than the period: SVD of the cycle matrix
            U_, sv, Vt = np.linalg.svd(Dc - self.mu, full_matrices=False)
            lam, V = sv**2 / max(Dc.shape[0] - 1, 1), Vt.T
        self.lam, self.V = np.maximum(lam, 0.0), V
        self.kmax = int(max(1, min(8, Dc.shape[0] - 2, V.shape[1] - 1)))

    @staticmethod
    def _best(zf, tmpl, nom, mx, T):
        P = tmpl.size
        best, bs = -np.inf, None
        tc = tmpl - tmpl.mean()
        for s in range(max(0, nom - mx), min(T - P, nom + mx) + 1):
            seg = zf[s : s + P]
            v = float(np.dot(seg - seg.mean(), tc))
            if v > best:
                best, bs = v, s
        return bs if bs is not None else nom

    def W(self, k):
        k = int(min(k, self.kmax))
        rest = self.lam[k:]
        s2 = max(float(rest.mean()) if rest.size else 1e-3, 1e-3, 1e-3 * float(self.lam.mean()))
        return self.V[:, :k] * np.sqrt(np.maximum(self.lam[:k] - s2, 1e-6)), s2

    def predict(self, z, vis, k, block=None):
        """(T,) prediction of every covered cell from the cycle's visible cells (vis False = hidden). block (int): each
        block of that many cells of a cycle is additionally hidden in turn (leave-one-out). Uncovered cells NaN.
        """
        T = z.shape[0]
        P = self.P
        Wk, s2 = self.W(k)
        kk = Wk.shape[1]
        acc = np.zeros(T)
        cnt = np.zeros(T)
        I = s2 * np.eye(kk)
        for s in self.starts:
            m = vis[s : s + P] & np.isfinite(z[s : s + P])
            y = np.where(m, np.clip(z[s : s + P], -CLIP, CLIP) - self.tmpl - self.mu, 0.0)
            Wm = Wk * m[:, None]
            G0 = Wm.T @ Wk
            b0 = Wm.T @ y
            if block is None:
                sc = np.linalg.solve(G0 + I, b0)
                acc[s : s + P] += self.tmpl + self.mu + Wk @ sc
                cnt[s : s + P] += 1
            else:
                for a in range(0, P, block):
                    e = min(P, a + block)
                    Wb = Wm[a:e]
                    sc = np.linalg.solve(G0 - Wb.T @ Wk[a:e] + I, b0 - Wb.T @ y[a:e])
                    acc[s + a : s + e] += self.tmpl[a:e] + self.mu[a:e] + Wk[a:e] @ sc
                    cnt[s + a : s + e] += 1
        out = np.full(T, np.nan)
        cv = cnt > 0
        out[cv] = acc[cv] / cnt[cv]
        return out

    def ks(self):
        return [k for k in (1, 2, 3, 4, 6, 8) if k <= self.kmax] or [1]


# ------------------------------------------------------------------------------------------------- hole errors
def hole_sse(pred, Z, holes, C):
    """per (bucket, channel): SSE, cell count, hole count over the holes (c, s, e) of pred vs Z (NaN pred -> skipped)"""
    sse = np.zeros((4, C))
    n = np.zeros((4, C))
    nh = np.zeros((4, C))
    for c, s, e in holes:
        b = bucket_of(e - s)
        p, x = pred[s:e, c], Z[s:e, c]
        ok = np.isfinite(p) & np.isfinite(x)
        if ok.sum() < (e - s) * 0.5:
            continue
        sse[b, c] += float(((p[ok] - x[ok]) ** 2).sum())
        n[b, c] += ok.sum()
        nh[b, c] += 1
    return sse, n, nh


# ------------------------------------------------------------------------------------------------- Part C hook
CACHE = os.environ.get("CREDO_CACHE", "runs/manifold_cache")


def load_lin(path):
    """LinModel from a cache file ml_model_d<d>.npz (final fit of the cell)"""
    a = np.load(path)
    m = LinModel.__new__(LinModel)
    m.d, m.C = int(a["d"]), int(a["C"])
    m.w = max(m.d, 1)
    m.mu, m.V, m.lam, m.kmax = a["mu"], a["V"], a["lam"], int(a["kmax"])
    m.m = m.mu.size
    return m


def resid_hook(ctx, params, art, gb2, gl2, preds2, meta):

    import json
    import os

    cfg = params.get("s2_resid") if isinstance(params.get("s2_resid"), dict) else {}
    parts = os.path.normpath(art or "").split(os.sep)
    rel = cfg.get("rel") or ("/".join(parts[-4:]) if len(parts) > 6 else None)
    d = os.path.join(CACHE, rel or "-")
    info = dict(rel=rel, used=False)
    meta["s2_resid"] = info
    if not rel or not os.path.exists(os.path.join(d, "ml.npz")):
        info["why"] = "no cache"
        return gb2, gl2, preds2
    hj = json.load(open(os.path.join(d, "holes.json")))
    if cfg.get("gate", "cell") == "cell" and not hj.get("ml_beats_vae_cell"):
        info["why"] = "gate"
        return gb2, gl2, preds2
    ml = np.load(os.path.join(d, "ml.npz"))
    sd_ = np.load(os.path.join(d, "std.npz"))
    med, sd = sd_["med"], sd_["sd"]
    dd, kk = ml["d"].astype(int), ml["k"].astype(int)
    models = {int(x): load_lin(os.path.join(d, f"ml_model_d{int(x)}.npz")) for x in np.unique(dd)}
    loc = bool(cfg.get("loc", True))

    def to_s(raw):
        return (raw - ctx.med) / ctx.q

    g0 = to_s(ml["pred"])
    ok = np.isfinite(g0)
    gb = np.where(ok, g0, gb2)
    gl = np.where(ok, g0, gl2) if loc else gl2

    def loo_s(Xs, M):
        xr = np.asarray(Xs, np.float64) * ctx.q + ctx.med
        Z = (xr - med) / sd
        vis = np.asarray(ctx.obs, bool) & np.isfinite(Z) & ~np.asarray(M, bool)
        out = np.full(Z.shape, np.nan)
        for c in range(Z.shape[1]):
            out[:, c] = models[int(dd[c])].loo(np.where(vis, Z, np.nan), vis, int(kk[c]), channels=[c])[
                :, c
            ]
        return to_s(out * sd + med)

    preds_v = preds2

    def preds_ml(Xs, M):
        g_b, g_l = preds_v(Xs, M)
        g = loo_s(Xs, M)
        f = np.isfinite(g)
        return np.where(f, g, g_b), (np.where(f, g, g_l) if loc else g_l)

    info.update(used=True, loc=loc, channels=int(ok.any(0).sum()))
    return gb, gl, preds_ml
