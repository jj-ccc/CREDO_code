import numpy as np

K_MIN = 2  # a row needs >= 2 simultaneously abnormal channels (only binds when ceil(frac x n) < 2, i.e. n <= 3 at 0.3)


def kth_largest(z, frac, min_cov=0.0, nobs=None):
    """(T,) k-th largest of min(|z|, ROW_CLIP) over the finite channels of each row, k = ceil(frac x n_finite)"""
    from ..judges.cpu import ROW_CLIP

    a = np.minimum(np.abs(np.asarray(z, np.float64)), ROW_CLIP)
    ok = np.isfinite(a)
    n = ok.sum(1)
    srt = -np.sort(np.where(ok, -a, np.inf), axis=1)  # descending, non-finite (-inf) last
    k = np.maximum(
        np.ceil(float(frac) * n - 1e-9).astype(np.int64), np.minimum(n, K_MIN)
    )  # >= K_MIN channels (low-C data)
    k = np.clip(k, 1, max(a.shape[1], 1))
    m = srt[np.arange(a.shape[0]), k - 1]
    m[n == 0] = np.nan
    if min_cov > 0 and nobs is not None:
        m[n < min_cov * np.maximum(nobs, 1)] = np.nan
    if np.isfinite(m).any():
        m[~np.isfinite(m)] = np.nanmedian(m)
    else:
        m[:] = np.nan
    return m


def row_lfdr_frac(z, frac, src="J123"):
    """z: open judges.npz (NpzFile / dict) -> (row_stat (T,), row_lfdr (T,)) under the relaxed definition; None when the
    cache lacks z_J1loc / z_J2"""
    from ..judges.cpu import ROW_MINCOV, row_lfdr_of

    keys = set(z.files) if hasattr(z, "files") else set(z)
    if "z_J2" not in keys or (src == "J123" and "z_J1loc" not in keys):
        return None
    zl = np.asarray(z["z_J1loc"], np.float64) if "z_J1loc" in keys else None
    nobs = np.isfinite(zl).sum(1) if zl is not None else None
    ev = {"J2": np.asarray(z["z_J2"], np.float64)}
    if src == "J123":
        ev["J1"] = zl
        if "z_J3" in keys:
            ev["J3"] = np.asarray(z["z_J3"], np.float64)
    ms = [kth_largest(v, frac, ROW_MINCOV.get(k, 0.0), nobs) for k, v in sorted(ev.items())]
    ms = [m for m in ms if np.isfinite(m).any()]
    if not ms:
        return None
    rs = np.mean(np.stack(ms), 0)
    lf, _ = row_lfdr_of(rs)
    return rs.astype(np.float32), np.asarray(lf, np.float32)


def row_hide_fill(sel, xw, ctx, rws, mode):

    obs = np.asarray(ctx.obs, bool)
    H = ~obs
    if rws is not None:
        for a_, b_ in zip(rws[0].tolist(), rws[1].tolist()):
            H[a_:b_, :] = True
    if mode == "pi":
        H |= obs & (np.asarray(ctx.pi, np.float64) == 0)
    else:
        assert mode == "rows", f"judges.row_hide: {mode}"
    last = sel.last
    sel.choice = None  # fresh selection on this hidden set
    g = sel(xw, H)
    sel.last = last
    return g


def row_hidden(ctx, mode):

    obs = np.asarray(ctx.obs, bool)
    H = ~obs
    if mode == "pi_all":
        H |= obs & (np.asarray(ctx.pi, np.float64) == 0)
    else:
        assert mode == "rows_all", f"judges.row_hide: {mode}"
    return H
