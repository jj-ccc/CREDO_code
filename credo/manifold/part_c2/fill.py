import numpy as np
import torch

from ..part_c.predict import MAX_ROWS, _dtype, _models, _prep, _release, _starts, _tri


@torch.inference_mode()
def _fill_one(model, x, vis, T, C, W, device, stride, max_rows):
    dev = torch.device(device)
    model.eval()
    dt = _dtype(model)
    Tp = x.shape[0]
    starts = _starts(Tp, W, stride)
    tri = _tri(W)
    nb = max(1, max_rows // max(C, 1))
    xt = torch.from_numpy(x).to(dev, dt)
    vt = torch.from_numpy(vis).to(dev)
    out = np.zeros((Tp, C))
    wsum = np.zeros(Tp)
    for a in range(0, len(starts), nb):
        st = starts[a : a + nb]
        idx = torch.as_tensor(np.asarray(st)[:, None] + np.arange(W)[None], device=dev)
        pred = model(xt[idx], vt[idx], sample=False)["mean"].double().cpu().numpy()
        for j, s in enumerate(st):
            out[s : s + W] += tri[:, None] * pred[j]
            wsum[s : s + W] += tri
    return out[:T] / wsum[:T, None]


def fill_predict(model, Xin, hidden, device, stride=512, max_rows=MAX_ROWS):
    from ..part_c.predict import no_tf32

    no_tf32()
    ms = _models(model)
    x, vis, T, C, Wm = _prep(ms[0], Xin, hidden)
    g = sum(_fill_one(m, x, vis, T, C, Wm, device, stride, max_rows) for m in ms)
    _release(device)
    return g / len(ms)


def _plateau_marks(xx, ok, min_run=8):
    """(T,) bool: visible cells inside a run of >= min_run equal consecutive visible values"""
    T = xx.shape[0]
    mark = np.zeros(T, bool)
    if T == 0:
        return mark
    same = np.r_[False, ok[1:] & ok[:-1] & (xx[1:] == xx[:-1])]
    start = np.flatnonzero(~same)
    end = np.r_[start[1:], T]
    for s, e in zip(start.tolist(), end.tolist()):
        if ok[s] and e - s >= min_run:
            mark[s:e] = True
    return mark


def int_predict(X, hidden, obs, stair_levels=None):
    X = np.asarray(X, np.float64)
    T, C = X.shape
    vis = np.asarray(obs, bool) & np.isfinite(X) & ~np.asarray(hidden, bool)
    g = np.where(vis, X, np.nan)
    t = np.arange(T)
    stair_c = set(int(c) for c in (stair_levels or {}))
    for c in range(C):
        v = vis[:, c]
        if v.all() or not v.any():
            if not v.any():
                g[:, c] = 0.0
            continue
        tv = t[v]
        xv = X[v, c]
        miss = ~v
        if c not in stair_c:
            g[miss, c] = np.interp(t[miss], tv, xv)
            continue
        pm = np.zeros(T, bool)
        idx = np.where(pm, t, -1)
        lastp = np.maximum.accumulate(idx)
        idx2 = np.where(pm, t, T)
        nextp = np.minimum.accumulate(idx2[::-1])[::-1]
        idxv = np.where(v, t, -1)
        lastv = np.maximum.accumulate(idxv)
        idxv2 = np.where(v, t, T)
        nextv = np.minimum.accumulate(idxv2[::-1])[::-1]
        s_ = np.flatnonzero(np.diff(np.r_[0, miss.astype(np.int8), 0]) == 1)
        e_ = np.flatnonzero(np.diff(np.r_[0, miss.astype(np.int8), 0]) == -1)
        for s, e in zip(s_.tolist(), e_.tolist()):
            lp = lastp[s - 1] if s > 0 else -1
            lp = lp if lp >= 0 else (lastv[s - 1] if s > 0 else -1)
            rp = nextp[e] if e < T else T
            rp = rp if rp < T else (nextv[e] if e < T else T)
            lval = X[lp, c] if lp >= 0 else (X[rp, c] if rp < T else 0.0)
            rval = X[rp, c] if rp < T else lval
            h = s + (e - s + 1) // 2
            g[s:h, c] = lval
            g[h:e, c] = rval
    return g


FILL_EDGES = (1, 4, 16, 64)  # completion buckets 1-3 / 4-15 / 16-63 / >= 64
MIN_HOLES = 30


def fill_bucket(L):
    return int(np.searchsorted(FILL_EDGES, np.asarray(L), side="right") - 1)


def _nav(vis, pm):
    """per channel index arrays (T,C): last visible <= t, first visible >= t, last / first plateau cell (-1 / T if none)"""
    T, C = vis.shape
    t = np.arange(T)[:, None]
    lastv = np.maximum.accumulate(np.where(vis, t, -1), axis=0)
    nextv = np.minimum.accumulate(np.where(vis, t, T)[::-1], axis=0)[::-1]
    lastp = np.maximum.accumulate(np.where(pm, t, -1), axis=0)
    nextp = np.minimum.accumulate(np.where(pm, t, T)[::-1], axis=0)[::-1]
    return lastv, nextv, lastp, nextp


def _interval_fill(X, nav, s, e, stair_c):
    """value at every cell t of hidden interval [s(t), e(t)) (arrays (T,)) per channel: linear between the visible
    neighbours outside the interval, staircase channels plateau hold (first half left, second half right)
    """
    lastv, nextv, lastp, nextp = nav
    T, C = X.shape
    t = np.arange(T)
    out = np.empty((T, C))
    sm1 = np.clip(s - 1, 0, T - 1)
    ec = np.clip(e, 0, T - 1)
    for c in range(C):
        il = np.where(s > 0, lastv[sm1, c], -1)
        ir = np.where(e < T, nextv[ec, c], T)
        if c in stair_c:
            pl = np.where(s > 0, lastp[sm1, c], -1)
            pr = np.where(e < T, nextp[ec, c], T)
            il, ir = np.where(pl >= 0, pl, il), np.where(pr < T, pr, ir)
            xl = np.where(il >= 0, X[np.clip(il, 0, T - 1), c], np.nan)
            xr = np.where(ir < T, X[np.clip(ir, 0, T - 1), c], np.nan)
            xl, xr = np.where(np.isfinite(xl), xl, xr), np.where(np.isfinite(xr), xr, xl)
            out[:, c] = np.where(t < s + (e - s + 1) // 2, xl, xr)
        else:
            xl = np.where(il >= 0, X[np.clip(il, 0, T - 1), c], np.nan)
            xr = np.where(ir < T, X[np.clip(ir, 0, T - 1), c], np.nan)
            w = np.where((il >= 0) & (ir < T), (t - il) / np.maximum(ir - il, 1), 0.0)
            xl2, xr2 = np.where(np.isfinite(xl), xl, xr), np.where(np.isfinite(xr), xr, xl)
            out[:, c] = xl2 + w * (xr2 - xl2)
    return np.where(np.isfinite(out), out, 0.0)


def int_masked(X, obs, M, stair_c, mode, block=128, step=64):
    """g_int under the manifold prediction's own hiding: mode 'blk' -> blocks of `block` cells on a `step` grid (two
    overlapping blocks per cell, averaged, as g_blk); mode 'loc' -> the cell alone. M cells are hidden as well.
    """
    X = np.asarray(X, np.float64)
    T, C = X.shape
    vis = np.asarray(obs, bool) & np.isfinite(X) & ~np.asarray(M, bool)
    xx = np.where(vis, X, 0.0)
    pm = np.zeros((T, C), bool)
    nav = _nav(vis, pm)
    t = np.arange(T)
    if mode == "loc":
        return _interval_fill(X, nav, t, t + 1, stair_c)
    acc = np.zeros((T, C))
    for ph in (0, step):
        b = ((t - ph) // block) * block + ph
        acc += _interval_fill(X, nav, b, b + block, stair_c)
    return acc / 2.0


def stair_set(ctx, stair):
    from ..common import DISC

    st = set(int(c) for c in np.flatnonzero(np.asarray(stair, bool))) if stair is not None else set()
    if getattr(ctx, "ctype", None) is not None:
        st |= set(int(c) for c in np.flatnonzero(np.asarray(ctx.ctype) == DISC))
    return st


def _pool_key(ctx, c, stc):
    ct = int(ctx.ctype[c]) if getattr(ctx, "ctype", None) is not None else 0
    return (ct, c in stc)


def choose_residual(ctx, X, g_model, g_int, M, stc):
    """per channel: True where g_int has the smaller RMSE than the manifold prediction on validation anchors (observed,
    not in M); channels with < MIN_HOLES anchor cells take the decision of their pooled type"""
    va = (
        np.asarray(ctx.val_anchor, bool)
        & np.asarray(ctx.obs, bool)
        & ~np.asarray(M, bool)
        & np.isfinite(X)
    )
    C = X.shape[1]
    sm = np.array([np.sum((X[va[:, c], c] - g_model[va[:, c], c]) ** 2) for c in range(C)])
    si = np.array([np.sum((X[va[:, c], c] - g_int[va[:, c], c]) ** 2) for c in range(C)])
    n = va.sum(0)
    pool = {}
    for c in range(C):
        k = _pool_key(ctx, c, stc)
        a = pool.setdefault(k, [0.0, 0.0, 0])
        a[0] += sm[c]
        a[1] += si[c]
        a[2] += n[c]
    out = np.zeros(C, bool)
    for c in range(C):
        if n[c] >= MIN_HOLES:
            out[c] = si[c] < sm[c]
        else:
            a = pool[_pool_key(ctx, c, stc)]
            out[c] = a[2] > 0 and a[1] < a[0]
    return out, dict(
        rmse_model=np.sqrt(sm / np.maximum(n, 1)).round(4).tolist(),
        rmse_int=np.sqrt(si / np.maximum(n, 1)).round(4).tolist(),
        n=n.tolist(),
    )


def carve_holes(val, lo, hi, rng, per_channel=60, max_tries=40):
    """hole mask (T,C): per channel up to `per_channel` holes with lengths uniform in [lo, hi], each inside a run of
    validation anchors with >= 1 anchor cell on both sides and >= the hole length of free space to other holes
    """
    T, C = val.shape
    H = np.zeros((T, C), bool)
    holes = []
    for c in range(C):
        v = val[:, c]
        d = np.diff(np.r_[0, v.astype(np.int8), 0])
        rs, re = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        okr = (re - rs) >= lo + 2
        rs, re = rs[okr], re[okr]
        if rs.size == 0:
            continue
        rl = re - rs
        cum = np.cumsum(rl)
        got = 0
        for _ in range(per_channel * max_tries // 10 + 1):
            if got >= per_channel:
                break
            L = int(rng.integers(lo, hi + 1))
            pos = rng.integers(0, int(cum[-1]), 10)
            for p in pos.tolist():
                j = int(np.searchsorted(cum, p, side="right"))
                st = rs[j] + (p - (cum[j] - rl[j]))
                if st < rs[j] + 1 or st + L > re[j] - 1:
                    continue
                a, b = max(0, st - L), min(T, st + 2 * L)
                if H[a:b, c].any():
                    continue
                H[st : st + L, c] = True
                holes.append((c, st, st + L))
                got += 1
                if got >= per_channel:
                    break
    return H, holes


def run_lengths(hid):
    """(T,C) int: length of the hidden run containing each hidden cell (0 elsewhere)"""
    T, C = hid.shape
    out = np.zeros((T, C), np.int64)
    for c in range(C):
        d = np.diff(np.r_[0, hid[:, c].astype(np.int8), 0])
        s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        for a, b in zip(s.tolist(), e.tolist()):
            out[a:b, c] = b - a
    return out


def choose_fill(ctx, X, hid, fill_fn, stc, rng):
    """per channel x completion bucket: True where g_int beats the completion prediction on carved validation holes
    (hidden = hid u holes); < MIN_HOLES holes for a channel-bucket -> pooled type decision. Returns ((C,4) bool, info).
    """
    va = (
        np.asarray(ctx.val_anchor, bool)
        & np.asarray(ctx.obs, bool)
        & ~np.asarray(hid, bool)
        & np.isfinite(X)
    )
    C = X.shape[1]
    rng_lo_hi = [(1, 3), (4, 15), (16, 63), (64, 256)]
    choice = np.zeros((C, 4), bool)
    info = {}
    for k, (lo, hi) in enumerate(rng_lo_hi):
        H, holes = carve_holes(va, lo, hi, rng)
        if not holes:
            continue
        gm = fill_fn(X, hid | H)
        gi = int_predict(X, hid | H, ctx.obs, {c: None for c in stc})
        sm, si, n = np.zeros(C), np.zeros(C), np.zeros(C, int)
        for c, a, b in holes:
            sm[c] += np.sum((X[a:b, c] - gm[a:b, c]) ** 2)
            si[c] += np.sum((X[a:b, c] - gi[a:b, c]) ** 2)
            n[c] += 1
        pool = {}
        for c in range(C):
            pk = _pool_key(ctx, c, stc)
            p = pool.setdefault(pk, [0.0, 0.0, 0])
            p[0] += sm[c]
            p[1] += si[c]
            p[2] += n[c]
        for c in range(C):
            if n[c] >= MIN_HOLES:
                choice[c, k] = si[c] < sm[c]
            else:
                p = pool[_pool_key(ctx, c, stc)]
                choice[c, k] = p[2] >= MIN_HOLES and p[1] < p[0]
        info[f"b{k}"] = dict(
            n_holes=n.tolist(), sse_model=sm.round(3).tolist(), sse_int=si.round(3).tolist()
        )
    return choice, info


def apply_fill_choice(g_fill, g_int, hid, choice):
    """per hidden run (channel c, length L): g_int where choice[c, bucket(L)] else g_fill"""
    if choice is None or not np.any(choice):
        return g_fill
    rl = run_lengths(np.asarray(hid, bool))
    b = np.where(rl > 0, np.searchsorted(FILL_EDGES, rl, side="right") - 1, -1)
    use = np.zeros(g_fill.shape, bool)
    for c in range(g_fill.shape[1]):
        for k in range(4):
            if choice[c, k]:
                use[:, c] |= b[:, c] == k
    return np.where(use, g_int, g_fill)
