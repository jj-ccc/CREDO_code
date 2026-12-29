"""Cross-fitted robust channel regressions and validation holes for independent evidence on VAE proposals."""

import numpy as np
from credo.manifold.part_c2 import selfcheck_common as sc
from credo.manifold.pipeline import run_id_of


def fit(ev):
    x = ev.x
    T, C = x.shape
    z = (x - ev.m) / ev.s
    # The target is never used as an input, including for tuning the amplitude.
    obs = np.isfinite(z)
    z0 = np.nan_to_num(z)
    if (ev.art / "mc_std.npz").exists():
        tr = np.load(ev.art / "mc_std.npz")["trusted"] & obs
    else:
        st = np.load(ev.art / "state_r2s.npz")
        j = np.load(ev.art / "v6_judges.npz")
        tr = sc.trusted_mask(x, st["pi1"], np.zeros_like(obs), j.get("lfdr_J3", None), ev.mask)
    h = sc.plan(x, tr, "hole", run_id_of(x), n_per=24)
    val = np.zeros_like(obs)
    for f in h:
        val[f.s : f.e, f.c] = True
    valid = np.zeros(C, bool)
    p = np.full_like(x, np.nan)
    fold = (np.arange(T) // 1024) % 2
    # Cross-channel regression is unstable on channels dominated by constant runs.
    active = ~ev.stair & (np.nanstd(x, axis=0) > 1e-10)
    if active.sum() < 2:
        return p, valid
    for k in (0, 1):
        take = fold != k
        trn = np.flatnonzero(take)
        if len(trn) > 12000:
            trn = trn[np.linspace(0, len(trn) - 1, 12000, dtype=int)]
        A = z0[trn]
        bobs = obs[trn]
        a = np.clip(A, -3.0, 3.0)
        co = np.nan_to_num(np.corrcoef(a.T))
        for c in np.flatnonzero(active):
            partners = np.flatnonzero(active & (np.arange(C) != c) & (abs(co[c]) > 0.09))
            if len(partners) == 0 or np.max(abs(co[c, partners])) < 0.44:
                continue
            partners = partners[np.argsort(-abs(co[c, partners]))[:10]]
            X = np.column_stack([np.ones(len(A)), A[:, partners]])
            y = A[:, c]
            ok = bobs[:, c] & np.all(bobs[:, partners], axis=1)
            w = ok & (np.max(abs(X), axis=1) < 5) & (abs(y) < 5)
            reg = np.eye(X.shape[1]) * 2e-4
            for _ in range(6):
                if w.sum() < 128:
                    break
                M = X[w]
                coef = np.linalg.solve(M.T @ M + len(M) * reg, M.T @ y[w])
                err = abs(X @ coef - y)
                w = ok & (err < max(0.01, 3.5 * np.median(err[ok])))
            if w.sum() < 128:
                continue
            ii = np.flatnonzero((fold == k) & np.all(obs[:, partners], axis=1))
            p[ii, c] = x.dtype.type(coef[0]) + z0[np.ix_(ii, partners)] @ coef[1:]
    raw = p * ev.s + ev.m
    for c in np.flatnonzero(active):
        ok = val[:, c] & np.isfinite(raw[:, c]) & np.isfinite(ev.gb[:, c])
        if ok.sum() < 40:
            continue
        # Blocks used by the frozen VAE and leave-channel-out predictions both hide the targets.
        d = abs((raw[ok, c] - x[ok, c]) / ev.s[c])
        b = abs((ev.gb[ok, c] - x[ok, c]) / ev.s[c])
        valid[c] = np.median(d) < 0.30 and np.mean(np.minimum(d, 1) ** 2) < np.mean(
            np.minimum(b, 1) ** 2
        )
    return raw, valid
