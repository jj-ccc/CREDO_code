import os
import time

import numpy as np

from .fill import FILL_EDGES, MIN_HOLES, _pool_key, carve_holes, int_predict, run_lengths

NAMES = ("fill", "rob", "avg", "lin")
RANGES = ((1, 3), (4, 15), (16, 63), (64, 256))
BUCKETS = ("1-3", "4-15", "16-63", ">=64")
Z_THR = 4.0
LOW_THR = 0.2
W_Z = 256


def judges_path(params, art):
    """judge cache of this cell: params judges_path (file or directory), else <art>/judges.npz (linked into the cell's
    artifact dir), else <ART>/judges/<rel>/judges.npz derived from art = <ART>/<version_variant>/<rel> (rel = 4 parts)
    """
    p = (params or {}).get("judges_path")
    cands = []
    if p:
        cands.append(os.path.join(p, "judges.npz") if os.path.isdir(p) else p)
    if art:
        cands.append(os.path.join(art, "judges.npz"))
        parts = os.path.normpath(art).split(os.sep)
        if len(parts) > 6:
            cands.append(os.sep.join(parts[:-5] + ["judges"] + parts[-4:] + ["judges.npz"]))
    for c in cands:
        if os.path.exists(c):
            return c
    return None


def judges_low(path, shape, thr=LOW_THR):
    """(T,C) bool: any judge lfdr_j < thr (lfdr_<j> (T,C); row_lfdr (T,) marks whole rows). Returns (mask or None, judges)"""
    if not path:
        return None, []
    try:
        d = np.load(path, allow_pickle=False)
    except Exception:
        return None, []
    low = np.zeros(shape, bool)
    used = []
    with np.errstate(invalid="ignore"):
        for k in d.files:
            if k.startswith("lfdr_"):
                a = np.asarray(d[k], np.float64)
                if a.shape == tuple(shape):
                    low |= np.isfinite(a) & (a < thr)
                    used.append(k[5:])
            elif k == "row_lfdr":
                a = np.asarray(d[k], np.float64).ravel()
                if a.size == shape[0]:
                    low |= (np.isfinite(a) & (a < thr))[:, None]
                    used.append("J4")
    return low, used


def apply_choice(cands, H, choice):
    """per hidden run (channel c, length L): cands[NAMES[choice[c, bucket(L)]]]; outside H (and choice 0): cands['fill']"""
    H = np.asarray(H, bool)
    out = np.array(cands["fill"], np.float64, copy=True)
    if choice is None or not np.any(choice):
        return out
    rl = run_lengths(H)
    b = np.clip(np.searchsorted(FILL_EDGES, rl, side="right") - 1, 0, 3)
    pick = np.asarray(choice)[np.arange(H.shape[1])[None, :], b]
    for j in range(1, len(NAMES)):
        use = H & (pick == j)
        if use.any():
            out[use] = np.asarray(cands[NAMES[j]], np.float64)[use]
    return out


class PullbackSelector:
    """callable(X scaled, hidden) -> selected pullback (see module docstring). fill_fn(Xs, H): completion forward; loc_fn(Xs, M):
    point-mask forward (local prediction, M hidden); stc: staircase / DISC channels (hold); low: (T,C) bool or None.
    """

    def __init__(
        self, ctx, fill_fn, loc_fn, stc, low=None, n_iter=3, info=None, use_lin=True, cands=None
    ):
        self.ctx, self.fill_fn, self.loc_fn = ctx, fill_fn, loc_fn
        self.cands = NAMES if cands is None else tuple(nm for nm in NAMES if nm in set(cands) | {"fill"})
        assert cands is None or not set(cands) - set(
            NAMES
        ), f"pullback_candidates: unknown {sorted(set(cands) - set(NAMES))}"
        self.use_lin = bool(use_lin) and "lin" in self.cands
        self.last = None
        self.stc = set(int(c) for c in stc)
        self.obs = np.asarray(ctx.obs, bool)
        self.low = None if low is None else (np.asarray(low, bool) & self.obs)
        self.n_iter = int(n_iter)
        self.base_info = dict(
            info or {},
            n_iter=self.n_iter,
            z_thr=Z_THR,
            low_thr=LOW_THR,
            use_lin=self.use_lin,
            low_cells=int(self.low.sum()) if self.low is not None else 0,
            obs_cells=int(self.obs.sum()),
        )
        if cands is not None:
            self.base_info["candidates"] = list(self.cands)
        self.reset()

    def reset(self):
        self.choice, self.sel, self.calls = None, {}, []

    def begin(self, missing_direct=True):
        """before one Part C call: fresh selection; missing cells filled directly by the selected pullback (writeback switch)"""
        from . import writeback as wb

        self.reset()
        wb.MISSING_DIRECT = bool(missing_direct)

    def end(self, o, art=None, tag="main"):
        """after the Part C call: switch off, record the selection in the summary and <art>/pullback_<tag>.json"""
        import json
        from . import writeback as wb

        wb.MISSING_DIRECT = False
        s = self.summary()
        o["summary"]["pullback"] = {
            k: s[k]
            for k in (
                "counts",
                "counts_evidence",
                "n_channel_bucket",
                "n_evidence",
                "low_cells",
                "judges",
                "seconds",
            )
            if k in s
        }
        if art:
            json.dump(
                s,
                open(os.path.join(art, f"pullback_{tag}.json"), "w"),
                default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v),
            )
        return s

    # ------------------------------------------------------------------------------------------ the three pullbacks
    def robust(self, Xs, H):
        Xs = np.asarray(Xs, np.float64)
        from .scale import local_scale

        ob = self.obs & np.isfinite(Xs)
        M = H | self.low if self.low is not None else H.copy()
        grow = [int((M & ob & ~H).sum())]
        g = None
        for _ in range(self.n_iter):
            g = self.loc_fn(Xs, M)
            r = np.where(ob, Xs - g, 0.0)
            r = np.where(np.isfinite(r), r, 0.0)
            s = local_scale(r, ob, W_Z, cand=M)
            M = H | (ob & (np.abs(r) > Z_THR * s))
            grow.append(int((M & ~H).sum()))
        self._grow = grow
        return np.asarray(g, np.float64)

    def candidates(self, Xs, H, need=NAMES):
        H = np.asarray(H, bool)
        need = set(need)
        out = {}
        if need & {"fill", "avg"}:
            out["fill"] = np.asarray(self.fill_fn(Xs, H), np.float64)
        if need & {"rob", "avg"}:
            out["rob"] = self.robust(Xs, H)
        if "avg" in need:
            out["avg"] = 0.5 * (out["fill"] + out["rob"])
        if "lin" in need:
            out["lin"] = int_predict(Xs, H, self.obs, {c: None for c in self.stc})
        return out

    # ------------------------------------------------------------------------------------------------- selection
    def select(self, Xs, H):
        from ..seeds import seed_of

        t0 = time.time()
        ctx = self.ctx
        Xs = np.asarray(Xs, np.float64)
        H = np.asarray(H, bool)
        rng = np.random.default_rng(seed_of(ctx.run_id, "v41_pullback", 0))
        va = np.asarray(ctx.val_anchor, bool) & self.obs & ~H & np.isfinite(Xs)
        C = Xs.shape[1]
        choice = np.zeros((C, 4), np.int8)
        src = np.full((C, 4), "none", object)  # evidence: channel / pooled / none
        info = {}
        for k, (lo, hi) in enumerate(RANGES):
            Hk, holes = carve_holes(va, lo, hi, rng)
            if not holes:
                info[BUCKETS[k]] = dict(n_holes=0)
                continue
            cd = self.candidates(Xs, H | Hk, self.cands)
            sse, n = np.zeros((len(NAMES), C)), np.zeros(C, np.int64)
            for c, a, b in holes:
                x = Xs[a:b, c]
                for j, nm in enumerate(NAMES):
                    if nm in cd:
                        sse[j, c] += float(np.sum((x - cd[nm][a:b, c]) ** 2))
                n[c] += 1
            ix = [
                j for j in range(3) if NAMES[j] in self.cands
            ]  # manifold candidates compared (all three = v41)
            pool = {}
            for c in range(C):
                p = pool.setdefault(_pool_key(ctx, c, self.stc), [np.zeros(len(NAMES)), 0])
                p[0] += sse[:, c]
                p[1] += n[c]
            for c in range(C):
                if n[c] >= MIN_HOLES:
                    S, src[c, k] = sse[:, c], "channel"
                else:
                    p = pool[_pool_key(ctx, c, self.stc)]
                    if p[1] < MIN_HOLES:
                        continue
                    S, src[c, k] = p[0], "pooled"
                j = int(np.argmin(S[:3])) if len(ix) == 3 else ix[int(np.argmin(S[ix]))]
                choice[c, k] = 3 if (self.use_lin and S[3] < S[j]) else j
            info[BUCKETS[k]] = dict(
                n_holes=n.tolist(),
                sse={nm: np.round(sse[j], 4).tolist() for j, nm in enumerate(NAMES) if nm in cd},
                rob_mask_growth=list(getattr(self, "_grow", [])),
            )
        self.choice = choice
        self.sel = dict(
            choice={BUCKETS[k]: [NAMES[i] for i in choice[:, k]] for k in range(4)},
            source={BUCKETS[k]: src[:, k].tolist() for k in range(4)},
            buckets=info,
            seconds=round(time.time() - t0, 2),
        )
        return choice

    def __call__(self, Xs, H):
        t0 = time.time()
        H = np.asarray(H, bool)
        if self.choice is None:
            self.select(Xs, H)
        need = {NAMES[i] for i in np.unique(self.choice)} | {"fill"}
        cd = self.candidates(Xs, H, need)
        self.last = cd
        g = apply_choice(cd, H, self.choice)
        self.calls.append(
            dict(
                need=sorted(need),
                hidden=int(H.sum()),
                seconds=round(time.time() - t0, 2),
                rob_mask_growth=list(getattr(self, "_grow", [])) if need & {"rob", "avg"} else None,
            )
        )
        return g

    def summary(self):
        """json-able record: selection per channel x bucket, counts (all / with evidence), per-call info"""
        out = dict(self.base_info, **self.sel, calls=self.calls)
        if self.choice is not None:
            cnt = {nm: int((self.choice == j).sum()) for j, nm in enumerate(NAMES)}
            srcs = np.array([self.sel["source"][b] for b in BUCKETS]).T  # (C,4)
            ev = srcs != "none"
            cnt_ev = {nm: int(((self.choice == j) & ev).sum()) for j, nm in enumerate(NAMES)}
            out.update(
                counts=cnt,
                counts_evidence=cnt_ev,
                n_channel_bucket=int(self.choice.size),
                n_evidence=int(ev.sum()),
            )
        return out
