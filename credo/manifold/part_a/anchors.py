"""CREDO A5 (and A7 re-selection later): anchors, volatility strata, two folds (spec 'A5 锚点、分层与两折').

Blocks   : per channel, runs of absolute-clean cells of length >= 64. Runs longer than max_block (1024 = one window W) are cut
           into ceil(L / 1024) near-equal pieces so that a channel whose clean cells form one long run (NSTDB: the clean
           first 5 minutes) is not assigned to the validation set (or the training set) as a whole.
Val/train: all blocks of all channels in global time order of their start (ties: channel index); every 5th block
           (index % 5 == 2) is a validation anchor (~20% of blocks), the others are training anchors. A channel that has
           blocks but received no validation block this way (few blocks; per-channel sigma_c needs one) gets its time-median
           block as validation anchor. Abs-clean cells in runs shorter than 64 are neither. Channels with no block at all
           are listed in ctx.meta['anchors']['channels_without_blocks'] (no anchors there; Part B/C need a fallback).
Strata   : v = MAD of first differences of X0 (d_t = x_t - x_{t-1}, d_0 = d_1) in a centered length-64 window [t-32, t+32)
           (truncated at the edges); 5 bins at the per-channel quintiles of v over the channel's observed cells
           (bin = number of quintile edges strictly below v; per-channel so every channel spreads over all bins);
           w_b = share of all observed cells (all channels) in bin b, w_hat_b = share of validation-anchor cells in bin b,
           w_val = w_b / w_hat_b on validation-anchor cells, 0 elsewhere (bins with w_hat_b = 0 contain no val cells).
Folds    : fold[t] = (t // 2048) % 2 (0 = A, 1 = B).
No randomness is used.
"""

import numpy as np
import numba as nb

from .lfdr import _runs, absolute_clean

MIN_BLOCK = 64
EVERY = 5
VAL_PHASE = 2
MAX_BLOCK = 1024
VOL_WIN = 64
N_BINS = 5
FOLD_BLOCK = 2048


@nb.njit(parallel=True, cache=True)
def rolling_mad(D, win):
    """per column: MAD (median |d - median d|, unscaled) over the centered window [t - win/2, t + win/2), truncated at edges"""
    T, C = D.shape
    out = np.empty((T, C))
    h = win // 2
    for c in nb.prange(C):
        buf = np.empty(win + 1)
        n = 0
        # initial window for t = 0: [0, min(T, h))
        for j in range(min(T, h)):
            v = D[j, c]
            i = n - 1
            while i >= 0 and buf[i] > v:
                buf[i + 1] = buf[i]
                i -= 1
            buf[i + 1] = v
            n += 1
        for t in range(T):
            if t > 0:
                rem = t - 1 - h  # leaves the window
                if rem >= 0:
                    v = D[rem, c]
                    i = 0
                    while i < n and buf[i] != v:
                        i += 1
                    for k in range(i, n - 1):
                        buf[k] = buf[k + 1]
                    n -= 1
                add = t + h - 1  # enters the window
                if add < T:
                    v = D[add, c]
                    i = n - 1
                    while i >= 0 and buf[i] > v:
                        buf[i + 1] = buf[i]
                        i -= 1
                    buf[i + 1] = v
                    n += 1
            if n == 0:
                out[t, c] = 0.0
                continue
            if n % 2 == 1:
                m = buf[n // 2]
            else:
                m = 0.5 * (buf[n // 2 - 1] + buf[n // 2])
            # merge the two sorted deviation sequences around m; need the order statistics k1, k2 (0-based)
            k2 = n // 2
            k1 = k2 if n % 2 == 1 else k2 - 1
            p = 0
            while p < n and buf[p] < m:
                p += 1
            li = p - 1
            ri = p
            d1 = 0.0
            d2 = 0.0
            for k in range(k2 + 1):
                if li < 0:
                    d = buf[ri] - m
                    ri += 1
                elif ri >= n:
                    d = m - buf[li]
                    li -= 1
                elif m - buf[li] <= buf[ri] - m:
                    d = m - buf[li]
                    li -= 1
                else:
                    d = buf[ri] - m
                    ri += 1
                if k == k1:
                    d1 = d
                if k == k2:
                    d2 = d
            out[t, c] = 0.5 * (d1 + d2)
    return out


def volatility(X0, win=VOL_WIN):
    D = np.empty_like(X0)
    D[1:] = np.diff(X0, axis=0)
    D[0] = D[1] if len(X0) > 1 else 0.0
    return rolling_mad(np.ascontiguousarray(D), win)


def vol_bins(v, obs, n_bins=N_BINS):
    T, C = v.shape
    b = np.zeros((T, C), np.int8)
    qs = np.arange(1, n_bins) / n_bins
    for c in range(C):
        m = obs[:, c]
        ref = v[m, c] if m.any() else v[:, c]
        edges = np.quantile(ref, qs)
        b[:, c] = np.searchsorted(edges, v[:, c], side="left").astype(np.int8)
    return b


def anchor_blocks(abs_clean, min_block=MIN_BLOCK, max_block=MAX_BLOCK):
    """list of (start, channel, end_exclusive) blocks, sorted in global time order"""
    blocks = []
    for c in range(abs_clean.shape[1]):
        s, e = _runs(np.ascontiguousarray(abs_clean[:, c]))
        L = e - s
        for a, b, l in zip(s[L >= min_block], e[L >= min_block], L[L >= min_block]):
            k = int(np.ceil(l / max_block))
            cuts = a + (np.arange(k + 1) * l) // k
            blocks.extend((int(cuts[i]), c, int(cuts[i + 1])) for i in range(k))
    blocks.sort()
    return blocks


def make_anchors(
    ctx,
    run_id=None,
    min_block=MIN_BLOCK,
    every=EVERY,
    max_block=MAX_BLOCK,
    vol_win=VOL_WIN,
    n_bins=N_BINS,
    fold_block=FOLD_BLOCK,
):
    """-> dict(train_anchor, val_anchor (T,C) bool, vol_bin (T,C) int8, w_val (T,C) float, fold (T,) int8)"""
    T, C = ctx.T, ctx.C
    ac = ctx.abs_clean
    if ac is None:
        ac = absolute_clean(ctx.pi, ctx.obs, (ctx.params or {}).get("tau_abs", 0.95))
    blocks = anchor_blocks(ac, min_block, max_block)
    is_val = np.array([i % every == VAL_PHASE % every for i in range(len(blocks))], bool)
    chan = np.array([c for _, c, _ in blocks], np.int64)
    for c in range(C):  # per-channel sigma_c needs val anchors in every channel that has blocks
        idx = np.flatnonzero(chan == c)
        if idx.size and not is_val[idx].any():
            is_val[idx[(idx.size - 1) // 2]] = True  # its time-median block
    train = np.zeros((T, C), bool)
    val = np.zeros((T, C), bool)
    for i, (a, c, b) in enumerate(blocks):
        (val if is_val[i] else train)[a:b, c] = True

    v = volatility(np.asarray(ctx.X0, np.float64), vol_win)
    vb = vol_bins(v, ctx.obs, n_bins)
    del v
    w_b = np.bincount(vb[ctx.obs].astype(np.int64), minlength=n_bins)[:n_bins].astype(float)
    w_b /= max(w_b.sum(), 1.0)
    wh = np.bincount(vb[val].astype(np.int64), minlength=n_bins)[:n_bins].astype(float)
    wh /= max(wh.sum(), 1.0)
    ratio = np.where(wh > 0, w_b / np.where(wh > 0, wh, 1.0), 0.0)
    w_val = np.where(val, ratio[vb], 0.0)

    fold = ((np.arange(T) // fold_block) % 2).astype(np.int8)
    if isinstance(getattr(ctx, "meta", None), dict):
        ctx.meta["anchors"] = dict(
            n_blocks=len(blocks),
            n_val_blocks=int(is_val.sum()),
            channels_without_blocks=[c for c in range(C) if not (chan == c).any()],
            train_cells=int(train.sum()),
            val_cells=int(val.sum()),
            w_b=w_b.tolist(),
            w_hat_b=wh.tolist(),
            bin_ratio=ratio.tolist(),
        )
    return dict(train_anchor=train, val_anchor=val, vol_bin=vb, w_val=w_val, fold=fold)
