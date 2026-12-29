import math
import os
import warnings

import numpy as np

CELL = ("J2", "J3", "J5", "J6", "J7")
JUDGES = ("J2", "J3", "J4", "J5", "J6", "J7", "J8")
EPS = 1e-3
ONE = 1.0 - 1e-6  # lfdr >= ONE: no evidence (one_missing)
VEC_MAX = 16  # segments up to this length: vectorised median by length


def parse(judges):
    """judges parameter -> config dict or None (None / {} = off)"""
    if not judges:
        return None
    w = {str(k): float(v) for k, v in (judges.get("w") or {}).items()}
    bad = sorted(set(w) - set(JUDGES))
    assert not bad, f"judges.w: unknown judge(s) {bad}"
    pm = str(judges.get("pi0", "mean"))
    assert pm in ("auto", "key", "mean"), f"judges.pi0: {pm}"
    rs = str(judges.get("row_src", "J123"))
    assert rs in ("J123", "J2"), f"judges.row_src: {rs}"
    rt = judges.get("row_thr")
    return dict(
        w=w,
        agree=bool(judges.get("agree")),
        row=bool(judges.get("row")),
        union=bool(judges.get("union")),
        eps=float(judges.get("eps", EPS)),
        pi0=pm,
        one_missing=bool(judges.get("one_missing", True)),
        veto=bool(judges.get("veto")),
        row_src=rs,
        row_thr=(None if rt is None else float(rt)),
        row_only=bool(judges.get("row_only")),
        row_max_len=int(judges.get("row_max_len", 3)),
        row_alpha=(None if judges.get("row_alpha") is None else float(judges["row_alpha"])),
        **({"row_frac": float(judges["row_frac"])} if judges.get("row_frac") is not None else {}),
        **({"row_hide": str(judges["row_hide"])} if judges.get("row_hide") is not None else {}),
    )


def atoms(zz, lf):
    """(T, C) bool: lfdr-1 cells whose z equals the channel's most frequent finite z value (when repeated >= 2 times)"""
    out = np.zeros(lf.shape, bool)
    for c in range(lf.shape[1]):
        v = zz[:, c]
        f = np.isfinite(v)
        if f.sum() < 2:
            continue
        u, n = np.unique(v[f], return_counts=True)
        k = int(n.argmax())
        if n[k] >= 2:
            out[:, c] = f & (v == u[k]) & (lf[:, c] >= ONE)
    return out


def row_runs(lf, thr, max_len=3):
    """runs of rows with finite lf < thr that are 1..max_len rows long -> (k, 2) int64 [s, e)"""
    hot = np.isfinite(lf) & (lf < thr)
    d = np.diff(np.r_[0, hot.astype(np.int8), 0])
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    k = (e - s) <= max_len
    return np.stack([s[k], e[k]], 1).astype(np.int64).reshape(-1, 2)


def seg_arrays(segs):
    n = len(segs)
    return (
        np.fromiter((int(s.c) for s in segs), np.int64, n),
        np.fromiter((int(s.s) for s in segs), np.int64, n),
        np.fromiter((int(s.e) for s in segs), np.int64, n),
    )


def seg_median(a, c, s, e):
    """(n,) median of the finite values of a over [s, e) (a (T, C): column c; a (T,): rows); NaN when none"""
    n = c.size
    out = np.full(n, np.nan)
    if n == 0:
        return out
    L = e - s
    two = a.ndim == 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for Lk in np.unique(L[(L >= 1) & (L <= VEC_MAX)]).tolist():
            idx = np.flatnonzero(L == Lk)
            rows = s[idx, None] + np.arange(Lk)[None, :]
            v = a[rows, c[idx, None]] if two else a[rows]
            out[idx] = np.nanmedian(v.astype(np.float64), axis=1)
    for i in np.flatnonzero(L > VEC_MAX).tolist():
        v = a[s[i] : e[i], c[i]] if two else a[s[i] : e[i]]
        v = v[np.isfinite(v)]
        if v.size:
            out[i] = float(np.median(v.astype(np.float64)))
    return out


def lr_of(med, pi0, eps=EPS):
    """likelihood ratio of a judge from its segment lfdr (NaN -> 1) and its cell null share"""
    m = np.clip(np.asarray(med, np.float64), eps, 1.0 - eps)
    p0 = min(max(float(pi0), eps), 1.0 - eps) if np.isfinite(pi0) else 1.0 - eps
    r = ((1.0 - m) / m) / ((1.0 - p0) / p0)
    return np.where(np.isfinite(med), r, 1.0)


def joint_accept(L_seg, lfdr, L_row, lfdr_row, n_obs, alpha):
    """null.accept over segments and rows together: longest prefix of the lfdr-ascending order with sum lfdr L / N <=
    alpha -> (acc_seg, acc_row)"""
    lf = np.concatenate(
        [np.where(np.isfinite(lfdr), lfdr, 1.0), np.where(np.isfinite(lfdr_row), lfdr_row, 1.0)]
    )
    L = np.concatenate([np.asarray(L_seg, np.float64), np.asarray(L_row, np.float64)])
    acc = np.zeros(lf.size, bool)
    if lf.size and n_obs > 0:
        order = np.argsort(lf, kind="stable")
        cum = np.cumsum(lf[order] * L[order]) / float(n_obs)
        acc[order[: int(np.searchsorted(cum, alpha * (1 + 1e-12), side="right"))]] = True
    n = len(L_seg)
    return acc[:n], acc[n:]


class Fusion:

    def __init__(self, cfg, path, T, C):
        self.cfg, self.T, self.C = cfg, int(T), int(C)
        w = cfg["w"]
        self.w = {j: float(w.get(j, 0.0)) for j in JUDGES if j != "J8"}
        self.w8 = float(w.get("J8", 1.0))
        self.eps = float(cfg.get("eps", EPS))
        self.lf, self.pi0, self.pi0_src = {}, {}, {}
        self.row_lfdr, self.row_segs, self.runs = (
            None,
            np.zeros((0, 2), np.int64),
            np.zeros((0, 5), np.int64),
        )
        self.path, self.found, self.keys = path, bool(path and os.path.exists(path)), []
        if self.found:
            with np.load(path, allow_pickle=False) as z:
                self.keys = sorted(z.files)
                load = lambda j: self.w[j] != 0 or cfg["agree"]
                for j in CELL:
                    k = f"lfdr_{j}"
                    if load(j) and k in z.files and z[k].shape == (self.T, self.C):
                        a = np.asarray(z[k], np.float32)
                        self.pi0[j] = self._pi0(z, j, a)
                        if cfg.get("veto"):  # near-veto reading: only the atoms are 'no evidence'
                            zk = f"z_{j}"
                            at = (
                                atoms(z[zk], a)
                                if (j in ("J2", "J5") and zk in z.files and z[zk].shape == a.shape)
                                else None
                            )
                            self.lf[j] = a if at is None else np.where(at, np.float32(np.nan), a)
                        else:
                            self.lf[j] = self._ev(a)
                src = cfg.get("row_src", "J123")
                rk, sk = (
                    ("row_lfdr", "row_segs") if src == "J123" else (f"row_lfdr_{src}", f"row_segs_{src}")
                )
                if rk in z.files and z[rk].shape == (self.T,):
                    self.row_lfdr = np.asarray(z[rk], np.float32)
                    if load("J4"):
                        self.lf["J4"] = self.row_lfdr if cfg.get("veto") else self._ev(self.row_lfdr)
                        self.pi0["J4"] = self._pi0(z, "J4", self.row_lfdr)
                if cfg.get("row_frac") is not None and cfg.get("row_thr") is not None:
                    from .rowrelax import row_lfdr_frac

                    rr = row_lfdr_frac(z, cfg["row_frac"], src)
                    self.row_lfdr = rr[1] if rr is not None else self.row_lfdr
                if cfg.get("row_thr") is not None and self.row_lfdr is not None:
                    self.row_segs = row_runs(
                        self.row_lfdr, float(cfg["row_thr"]), int(cfg.get("row_max_len", 3))
                    )
                elif sk in z.files and z[sk].size:
                    self.row_segs = np.asarray(z[sk], np.int64).reshape(-1, 2)
                elif src != "J123" and self.row_lfdr is not None:
                    self.row_segs = row_runs(self.row_lfdr, 0.5)
                if "runs" in z.files and z["runs"].size:
                    self.runs = np.asarray(z["runs"], np.int64).reshape(-1, 5)
        self.voters = [j for j in ("J2", "J3", "J4", "J5", "J6", "J7") if j in self.lf]
        self.active = [j for j in self.voters if self.w[j] != 0]

    def _ev(self, a):
        """segment-evidence copy: lfdr exactly 1 -> NaN (no evidence) when one_missing"""
        return np.where(a >= ONE, np.float32(np.nan), a) if self.cfg.get("one_missing", True) else a

    def _pi0(self, z, j, lf):
        k, mode = f"pi0_{j}", self.cfg.get("pi0", "mean")
        key = float(z[k]) if k in z.files else float("nan")
        if mode == "key" or (mode == "auto" and self.eps < key < 1.0 - self.eps):
            self.pi0_src[j] = "key"
            return key
        v = lf[np.isfinite(lf)]
        self.pi0_src[j] = "mean"
        return float(np.mean(v, dtype=np.float64)) if v.size else float("nan")

    def describe(self):
        return dict(
            path_found=self.found,
            w={**self.w, "J8": self.w8},
            agree=self.cfg["agree"],
            row=self.cfg["row"],
            union=self.cfg["union"],
            eps=self.eps,
            one_missing=self.cfg.get("one_missing", True),
            veto=self.cfg.get("veto", False),
            active=list(self.active),
            pi0={j: round(float(v), 6) for j, v in self.pi0.items()},
            pi0_src=dict(self.pi0_src),
            n_runs=int(len(self.runs)),
            n_row_segs=int(len(self.row_segs)),
            row_src=self.cfg.get("row_src", "J123"),
            row_thr=self.cfg.get("row_thr"),
            voters=list(self.voters),
            **({"row_only": True} if self.cfg.get("row_only") else {}),
            **({"row_max_len": self.cfg["row_max_len"]} if self.cfg.get("row_max_len", 3) != 3 else {}),
            **({"row_alpha": self.cfg["row_alpha"]} if self.cfg.get("row_alpha") is not None else {}),
            **({"row_frac": self.cfg["row_frac"]} if self.cfg.get("row_frac") is not None else {}),
            **({"row_hide": self.cfg["row_hide"]} if self.cfg.get("row_hide") is not None else {}),
        )

    # ------------------------------------------------------------------------------------------------ 3.2 / 3.4
    def fuse(self, segs, lfdr, p):
        """posterior odds x prod LR_j^w_j (0 < p < 1) and the agreement gate -> (lfdr, p, fail (n,) bool or None, info)"""
        n = len(segs)
        if n == 0 or (not self.active and not self.cfg["agree"]):
            return lfdr, p, None, {}
        c, s, e = seg_arrays(segs)
        mult = np.ones(n)
        votes = (np.asarray(lfdr) < 0.5).astype(np.int64)  # J1 (incl. the A6 factor)
        cover = {}
        for j in self.voters:
            med = seg_median(self.lf[j], c, s, e)
            cover[j] = float(np.mean(np.isfinite(med)))
            if self.w[j] != 0:
                r = lr_of(med, self.pi0[j], self.eps)
                if self.cfg.get("veto"):
                    r = np.where(np.isfinite(med) & (med >= 1.0 - self.eps), self.eps, r)
                mult *= r ** self.w[j]
            votes += np.isfinite(med) & (med < 0.5)
        lfdr, p = np.array(lfdr, np.float64, copy=True), np.array(p, np.float64, copy=True)
        adj = (mult != 1.0) & (p > 0) & (p < 1)
        if adj.any():
            o = p[adj] / (1.0 - p[adj]) * mult[adj]
            p[adj] = o / (1.0 + o)
            lfdr[adj] = 1.0 - p[adj]
        fail = None
        if self.cfg["agree"]:
            fail = votes < 2
            lfdr[fail], p[fail] = 1.0, 0.0
        info = dict(
            n=n,
            n_adj=int(adj.sum()),
            n_up=int((adj & (mult > 1)).sum()),
            n_down=int((adj & (mult < 1)).sum()),
            coverage=cover,
            n_agree_fail=(int(fail.sum()) if fail is not None else None),
        )
        return lfdr, p, fail, info

    # ------------------------------------------------------------------------------------------------------ 3.1
    def union_candidates(self, ctx, xw, g_blk, R, segs, stair, stair_mode):
        """new Seg2 candidates from the judges' runs (and J4 row segments unless 'row'), see module docstring"""
        from ..common import CONT, DISC
        from . import segment as S

        T, C = self.T, self.C
        iv = {}
        for jid, ch, a, b, kind in self.runs.tolist():
            if 0 <= ch < C and 0 <= a < b <= T:
                iv.setdefault(int(ch), []).append((int(a), int(b), int(kind)))
        if not self.cfg["row"]:
            for a, b in self.row_segs.tolist():
                if 0 <= a < b <= T:
                    for ch in range(C):
                        iv.setdefault(ch, []).append((int(a), int(b), 0))
        if not iv:
            return []
        cnt = np.zeros((T + 1, C), np.int64)  # J1 coverage, prefix sums per channel
        m1 = np.zeros((T, C), bool)
        for sg in segs:
            m1[int(sg.s) : int(sg.e), sg.c] = True
        cnt[1:] = np.cumsum(m1, 0)
        cuts = None
        if getattr(ctx, "fold", None) is not None:
            cuts = (np.flatnonzero(np.diff(np.asarray(ctx.fold)) != 0) + 1).astype(np.int64)
        obs = np.asarray(ctx.obs, bool) & np.isfinite(xw)
        betas = S.penalties(T)
        out = []
        for ch in sorted(iv):
            ct = int(ctx.ctype[ch]) if ctx.ctype is not None else CONT
            if ct == DISC:
                continue
            st_c = bool(stair[ch]) if stair is not None else False
            md = S.stair_mode_of(stair_mode[ch] if isinstance(stair_mode, (list, tuple)) else stair_mode)
            al = S.allowed_types(ct, st_c, None, md)
            sr = st_c and md in ("A", "AB")
            med, q = float(ctx.med[ch]), float(ctx.q[ch])
            arrs = None
            merged = []
            for a, b, k in sorted(iv[ch]):
                if merged and a <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], b)
                    merged[-1][2].add(k)
                else:
                    merged.append([a, b, {k}])
            pieces = []
            for a, b, ks in merged:
                if cnt[b, ch] - cnt[a, ch] > 0 or not obs[a:b, ch].any():
                    continue  # J1 keeps its segment; others only give evidence
                sa, sb_ = S._split_at(np.array([a]), np.array([b]), cuts)
                for a2, b2 in zip(sa.tolist(), sb_.tolist()):
                    if obs[a2:b2, ch].any():
                        pieces.append((a2, b2, ks))
            if not pieces:
                continue
            arrs = S.channel_arrays(
                xw[:, ch],
                g_blk[:, ch],
                R["z_blk"][:, ch],
                R["z_loc"][:, ch],
                R["s_blk"][:, ch],
                R["rho"][:, ch],
                ctx.obs[:, ch],
            )
            xx, xo, g, zb, okb, zl, okl, sbk, rh = arrs
            qz = S.stair_quantum(xx, xo) if sr else 0.0
            extra = {"stair": st_c, "ctype": ct, "bypass": True, "union": True}
            if st_c and md == "B":
                extra["snapB"] = True
            for a, b, ks in pieces:
                nck = -(-(b - a) // S.MAXLEN)
                bounds = [a + ((b - a) * i) // nck for i in range(nck + 1)]
                for s0, e0 in zip(bounds[:-1], bounds[1:]):
                    sg = self._typed(
                        ch, s0, e0, ks, ct, st_c, sr, al, qz, med, q, extra, arrs, betas, S, ctx
                    )
                    if sg is not None:
                        out.append(sg)
        return out

    def _typed(self, ch, s0, e0, ks, ct, st_c, sr, al, qz, med, q, extra, arrs, betas, S, ctx):
        xx, xo, g, zb, okb, zl, okl, sbk, rh = arrs
        L = e0 - s0
        if not xo[s0:e0].any():
            return None
        ex = dict(extra)
        if ctx.fold is not None:
            ex["fold"] = int(ctx.fold[s0])
        if ks == {1} and L >= S.STUCK_MIN and not st_c:  # zero-difference run -> stuck (level-like Z)
            Zs, n, rb, Le = S._level_like_z(zb, okb, rh, s0, e0)
            v = float(xx[s0:e0][xo[s0:e0]][0])
            p = {
                "L": L,
                "n_obs": n,
                "rho": rb,
                "L_eff": Le,
                "v_scaled": v,
                "v": v * q + med,
                "forced": True,
                **ex,
            }
            return S.Seg2(int(ch), int(s0), int(e0), "stuck", p, Zs)
        if L <= S.SPIKE_MAX and al[S.SPIKE]:  # 1-3 cells -> spike (bypass statistic)
            okz = okl[s0:e0]
            if not okz.any():
                return None
            zz = zl[s0:e0][okz]
            p = {
                "L": L,
                "n_obs": int(okz.sum()),
                "rho": 0.0,
                "L_eff": float(okz.sum()),
                "mu_z": float(np.mean(zz)),
                **ex,
            }
            return S.Seg2(int(ch), int(s0), int(e0), "spike", p, float(np.mean(zz) * math.sqrt(zz.size)))
        Pf, Pi, SL, nxt = S._build(
            s0, e0, xx, xo, g, zb, okb, zl, okl, sbk, med / q, S.LAGS, bool(al[S.SHIFT])
        )
        cset = np.zeros(0)
        best, bm = np.inf, -1
        for m in range(1, S.NT):
            if (
                not al[m]
                or L < (1 if (sr and m == S.LEVEL) else S.MINLEN[m])
                or (m == S.SPIKE and L > S.SPIKE_MAX)
            ):
                continue
            if m == S.SHIFT and SL.shape[1] == 0:
                continue
            cst = float(S._cost(m, 0, L, Pf, Pi, SL, nxt, cset, xx, xo, s0, S._NORL)) + float(betas[m])
            if cst < best:
                best, bm = cst, m
        if bm < 0 or not np.isfinite(best):
            return None
        st = np.empty(S._NS)
        S._seg_stats(bm, 0, L, s0, Pf, Pi, SL, cset, xx, xo, g, okb, sbk, rh, S.LAGS, st)
        if sr and bm == S.LEVEL:  # staircase rule A: go and return, plateau writeback
            ok_r, pre, post = S.stair_return(xx, xo, int(s0), int(e0), qz)
            if not ok_r:
                return None
            pl = 0.5 * (pre + post)
            ex.update(pre=pre, post=post, plateau=pl, plateau_raw=pl * q + med, quantum=qz)
        if bm == S.STUCK:
            Zs, n, rb, Le = S._level_like_z(zb, okb, rh, s0, e0)
            pr = S._params(bm, st, s0, e0, ch, med, q, dict(ex, forced=True))
            pr.update(n_obs=n, rho=rb, L_eff=Le)
            return S.Seg2(int(ch), int(s0), int(e0), "stuck", pr, Zs)
        return S.Seg2(
            int(ch),
            int(s0),
            int(e0),
            S.TYPE_NAMES[bm],
            S._params(bm, st, s0, e0, ch, med, q, ex),
            float(st[S.S_Z]),
        )

    # ------------------------------------------------------------------------------------------------------ 4.3
    def rows(self, obs):
        """J4 row segments -> (s (k,), e (k,), lfdr (k,), L observed cells (k,)); rows without finite lfdr dropped"""
        if self.row_lfdr is None or not len(self.row_segs):
            z = np.zeros(0, np.int64)
            return z, z, np.zeros(0), z
        s = np.clip(self.row_segs[:, 0], 0, self.T)
        e = np.clip(self.row_segs[:, 1], 0, self.T)
        ok = e > s
        s, e = s[ok], e[ok]
        lf = seg_median(self.row_lfdr, np.zeros(s.size, np.int64), s, e)
        cs = np.concatenate([[0], np.cumsum(np.asarray(obs, bool).sum(1))])
        L = cs[e] - cs[s]
        keep = np.isfinite(lf) & (L > 0)
        return s[keep], e[keep], lf[keep], L[keep]

    def row_segments(self, obs, s, e, p):
        """accepted rows -> per-channel Seg2 'spike' segments (writeback = the pullback) and their p"""
        from .segment import Seg2

        obs = np.asarray(obs, bool)
        out, pp = [], []
        for a, b, pj in zip(s.tolist(), e.tolist(), np.asarray(p).tolist()):
            for ch in range(self.C):
                n = int(obs[a:b, ch].sum())
                if n:
                    out.append(
                        Seg2(
                            ch,
                            int(a),
                            int(b),
                            "spike",
                            {
                                "L": b - a,
                                "n_obs": n,
                                "rho": 0.0,
                                "L_eff": float(n),
                                "row": True,
                                "bypass": True,
                            },
                            float("nan"),
                        )
                    )
                    pp.append(pj)
        return out, np.asarray(pp, np.float64)
