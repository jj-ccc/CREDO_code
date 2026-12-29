"""CREDO A2: channel types and channel grouping (spec 'A2 通道类型与分组').

Types, checked in this order (first rule that holds wins), all on observed cells, using ctx.stats from prep.channel_stats:
  1. DISC  : the (at most) 10 most frequent distinct values cover >= 99% of observed cells (stats['unique_cover'];
             a channel with <= 10 distinct values covers 100%). levels = the fewest most-frequent values that reach 99%
             coverage (<= 10; off-level values of erroneous cells are not levels), sorted, in scaled units.
  2. COUNT : >= 99% of first differences (of the observed subsequence) are >= 0 (stats['frac_nonneg_diff']).
  3. BOUND : >= 1% of observed cells equal the channel's min or max exactly (stats['frac_at_minmax']).
  4. CONT  : everything else.
Grouping: average linkage on the distance 1 - |R| (R = Spearman correlation of first differences), cut at height 0.4
(within-group |rho| >= 0.6 on average); a group with more than 12 channels is split at its own top merge (= cut just below
that merge height) recursively until every group has <= 12 channels (on a homogeneous oversize group this peels off single
channels, which then count as isolated). Singleton groups are isolated channels.
Partners: top-3 channels by |R| excluding self (ties -> lower channel index); -1 where fewer than 3 other channels exist.
"""

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from ..common import BOUND, CONT, COUNT, DISC

DISC_MAX_LEVELS = 10
DISC_COVER = 0.99
COUNT_FRAC = 0.99
BOUND_FRAC = 0.01
GROUP_CUT = 0.4
GROUP_MAX = 12
N_PARTNERS = 3


def _stat(ctx, name, c, fallback):
    st = ctx.stats or {}
    if name in st and st[name] is not None:
        return float(st[name][c])
    return fallback(c)


PLATEAU_MIN_RUN = 8
PLATEAU_MAX_LEVELS = 10
PLATEAU_NEAR = 0.10  # near a plateau value: within 10 % of the median adjacent plateau difference
PLATEAU_COVER = 0.70


def plateau_values(x, obs, min_run=PLATEAU_MIN_RUN):
    """sorted distinct values of the runs of >= min_run equal consecutive observed cells of one channel (scaled units)"""
    from ..part_c2.segment import _zero_grad_runs

    x = np.asarray(x, np.float64)
    xo = np.ascontiguousarray(np.asarray(obs, bool) & np.isfinite(x))
    xx = np.ascontiguousarray(np.where(xo, x, 0.0))
    st, en = _zero_grad_runs(xx, xo, min_run)
    return np.unique(xx[np.asarray(st, np.int64)]) if len(st) else np.zeros(0)


def plateau_tol(levels):

    lv = np.asarray(levels, np.float64)
    return PLATEAU_NEAR * float(np.median(np.diff(lv))) if lv.size >= 2 else 0.0


def near_levels(x, levels, tol):
    """bool: |x - nearest level| <= tol (+ round-off)"""
    lv = np.asarray(levels, np.float64)
    x = np.asarray(x, np.float64)
    i = (
        np.clip(np.searchsorted(lv, x), 1, max(lv.size - 1, 1))
        if lv.size > 1
        else np.zeros(x.shape, np.int64)
    )
    d = np.minimum(np.abs(x - lv[i - 1]), np.abs(x - lv[i])) if lv.size > 1 else np.abs(x - lv[0])
    return d <= tol + 1e-9 * np.maximum(1.0, np.abs(x))


def plateau_disc(x, obs):

    v = plateau_values(x, obs)
    o = np.asarray(obs, bool) & np.isfinite(np.asarray(x, np.float64))
    if v.size == 0 or v.size > PLATEAU_MAX_LEVELS or not o.any():
        return False, v
    return (
        bool(np.mean(near_levels(np.asarray(x, np.float64)[o], v, plateau_tol(v))) >= PLATEAU_COVER),
        v,
    )


def channel_types(ctx, rule="v28"):

    C = ctx.C
    ctype = np.full(C, CONT, np.int8)
    levels = [None] * C
    for c in range(C):
        v = ctx.X[ctx.obs[:, c], c]
        if v.size == 0:
            continue
        vals, cnt = None, None

        def _uc(_c):
            nonlocal vals, cnt
            vals, cnt = np.unique(v, return_counts=True)
            return np.sort(cnt)[::-1][:DISC_MAX_LEVELS].sum() / v.size

        def _nn(_c):
            d = np.diff(v)
            return float(np.mean(d >= 0)) if d.size else 1.0

        def _mm(_c):
            return float(np.mean((v == v.min()) | (v == v.max())))

        if rule == "v28":
            isd, pv = plateau_disc(ctx.X[:, c], ctx.obs[:, c])
            if isd:
                ctype[c] = DISC
                levels[c] = np.asarray(pv, np.float64)
                continue
            cover = -1.0
        else:
            cover = _stat(ctx, "unique_cover", c, _uc)
        if cover >= DISC_COVER:
            if vals is None:
                vals, cnt = np.unique(v, return_counts=True)
            order = np.argsort(-cnt, kind="stable")[:DISC_MAX_LEVELS]
            k = int(
                np.searchsorted(np.cumsum(cnt[order]) / v.size, DISC_COVER - 1e-12) + 1
            )  # fewest values reaching 99%
            ctype[c] = DISC
            levels[c] = np.sort(vals[order[: min(k, len(order))]]).astype(np.float64)
        elif _stat(ctx, "frac_nonneg_diff", c, _nn) >= COUNT_FRAC:
            ctype[c] = COUNT
        elif _stat(ctx, "frac_at_minmax", c, _mm) >= BOUND_FRAC:
            ctype[c] = BOUND
    return ctype, levels


def _split(idx, D, cut, max_size):
    """average-linkage clusters of channels idx (distance matrix D over all channels); recursive split of oversize groups"""
    idx = np.asarray(idx)
    if len(idx) == 1:
        return [list(map(int, idx))]
    sub = D[np.ix_(idx, idx)]
    Z = linkage(squareform(sub, checks=False), method="average")
    lab = fcluster(Z, t=cut, criterion="distance")
    out = []
    for g in np.unique(lab):
        members = idx[lab == g]
        if len(members) > max_size:
            sz = D[np.ix_(members, members)]
            Zg = linkage(squareform(sz, checks=False), method="average")
            h = float(Zg[-1, 2])  # top merge of this group
            lower = np.nextafter(h, -np.inf)
            if lower < 0:
                lower = 0.0
            lab2 = fcluster(Zg, t=lower, criterion="distance")
            if len(np.unique(lab2)) < 2:  # all distances equal: split by index halves (deterministic)
                lab2 = (np.arange(len(members)) >= len(members) // 2).astype(int) + 1
            for g2 in np.unique(lab2):
                out.extend(_split(members[lab2 == g2], D, lower, max_size))
        else:
            out.append(sorted(map(int, members)))
    return out


def grouping(ctx, cut=GROUP_CUT, max_size=GROUP_MAX, n_partners=N_PARTNERS):
    """-> (group (C,) int, groups list[list[int]] (sorted by first channel), isolated (C,) bool, partners (C,3) int)"""
    C = ctx.C
    R = np.nan_to_num(np.asarray(ctx.R, np.float64), nan=0.0)
    A = np.clip(np.abs(R), 0.0, 1.0)
    D = 1.0 - A
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    if C == 1:
        groups = [[0]]
    else:
        groups = _split(np.arange(C), D, cut, max_size)
    groups = sorted((sorted(g) for g in groups), key=lambda g: g[0])
    group = np.zeros(C, np.int64)
    for k, g in enumerate(groups):
        group[g] = k
    isolated = np.array([len(groups[group[c]]) == 1 for c in range(C)], bool)
    partners = np.full((C, n_partners), -1, np.int64)
    for c in range(C):
        a = A[c].copy()
        a[c] = -np.inf
        order = np.argsort(-a, kind="stable")
        order = order[order != c][:n_partners]
        partners[c, : len(order)] = order
    return group, groups, isolated, partners
