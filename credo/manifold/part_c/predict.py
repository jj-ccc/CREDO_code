import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.signal import welch  # noqa: E402

MAX_ROWS = 4096  # max (window-pass x channel) sequences per forward call
PHI_MAX = 0.95
MIN_CELLS = 32


# ---------------------------------------------------------------------------------------------------------------------
def color_subsets(partners, C, n_colors=4):
    """greedy colouring of the (undirected) partner graph -> subset (C,) int. No channel shares a subset with any of its
    partners (either direction). C < 4 -> each channel its own subset. Largest-degree-first; among the free colours the
    least-used one is taken (balanced ~25% subsets). If all 4 colours are blocked (possible: undirected degree can
    exceed 3) a 5th, 6th, ... colour is opened, so the number of subsets is max(subset) + 1 >= 4."""
    C = int(C)
    if C < n_colors:
        return np.arange(C, dtype=np.int64)
    adj = [set() for _ in range(C)]
    if partners is not None:
        P = np.asarray(partners)
        for c in range(min(C, len(P))):
            for p in np.atleast_1d(P[c]):
                p = int(p)
                if 0 <= p < C and p != c:
                    adj[c].add(p)
                    adj[p].add(c)
    order = sorted(range(C), key=lambda c: (-len(adj[c]), c))
    col = -np.ones(C, np.int64)
    used = [0] * n_colors
    for c in order:
        taken = {int(col[p]) for p in adj[c] if col[p] >= 0}
        free = [k for k in range(len(used)) if k not in taken]
        if not free:
            used.append(0)
            free = [len(used) - 1]
        k = min(free, key=lambda j: (used[j], j))
        col[c] = k
        used[k] += 1
    return col


# ---------------------------------------------------------------------------------------------------------------------
def _starts(T, W, stride):
    if T <= W:
        return [0]
    s = list(range(0, T - W + 1, stride))
    if s[-1] != T - W:
        s.append(T - W)
    return s


def _tri(W):
    i = np.arange(W)
    return (np.minimum(i, W - 1 - i) + 1.0) / (W / 2.0)


def _prep(model, Xin, hidden0):
    Xin = np.asarray(Xin, np.float64)
    T, C = Xin.shape
    vis = np.isfinite(Xin)
    if hidden0 is not None:
        vis &= ~np.asarray(hidden0, bool)
    x = np.where(vis, Xin, 0.0)
    W = int(model.W)
    if T < W:  # pad: unavailable cells
        x = np.concatenate([x, np.zeros((W - T, C))], 0)
        vis = np.concatenate([vis, np.zeros((W - T, C), bool)], 0)
    return x, vis, T, C, W


def _models(model):
    return list(model) if isinstance(model, (list, tuple)) else [model]


def _dtype(m):
    return next(m.parameters()).dtype


def _block_masks(W, block, block_stride):
    n_pos = W // block_stride
    bm = np.zeros((n_pos, W), bool)
    for k in range(n_pos):
        bm[k, (k * block_stride + np.arange(block)) % W] = True
    cover = bm.sum(0)
    assert cover.min() == cover.max(), "blocks must cover every cell equally often"
    return bm, int(cover[0])


@torch.inference_mode()
def _rolling_one(model, x, vis, T, C, W, device, subsets, stride, block, block_stride, batch, max_rows):
    dev = torch.device(device)
    model.eval()
    dt = _dtype(model)
    Tp = x.shape[0]
    starts = _starts(Tp, W, stride)
    tri = _tri(W)
    bm_np, cover = _block_masks(W, block, block_stride)
    n_pos = bm_np.shape[0]
    bm = torch.from_numpy(bm_np).to(dev)
    subsets = np.asarray(subsets, np.int64)
    sel_list = [np.flatnonzero(subsets == s) for s in range(int(subsets.max()) + 1)]
    sel_list = [s for s in sel_list if s.size]
    eff = max(1, min(int(batch), max_rows // max(C, 1)))
    n_w = max(1, eff // n_pos)  # windows per chunk
    xt = torch.from_numpy(x).to(dev, dt)
    vt = torch.from_numpy(vis).to(dev)
    out = np.zeros((Tp, C))
    wsum = np.zeros(Tp)
    for a in range(0, len(starts), n_w):
        st = starts[a : a + n_w]
        idx = torch.as_tensor(np.asarray(st)[:, None] + np.arange(W)[None], device=dev)
        xw, vw = xt[idx], vt[idx]  # (nw,W,C)
        nw = len(st)
        acc = torch.zeros(nw, W, C, dtype=dt, device=dev)
        items_i = np.repeat(np.arange(nw), n_pos)
        items_k = np.tile(np.arange(n_pos), nw)
        for sel in sel_list:
            sel_t = torch.as_tensor(sel, device=dev)
            cm = torch.zeros(C, dtype=torch.bool, device=dev)
            cm[sel_t] = True
            hide = bm[:, :, None] & cm[None, None, :]  # (n_pos,W,C)
            buf = torch.zeros(nw, W, len(sel), dtype=dt, device=dev)
            for b0 in range(0, len(items_i), eff):
                ii = torch.as_tensor(items_i[b0 : b0 + eff], device=dev)
                kk = torch.as_tensor(items_k[b0 : b0 + eff], device=dev)
                xb = xw.index_select(0, ii)
                vb = vw.index_select(0, ii) & ~hide.index_select(0, kk)
                pred = model(xb, vb, chan_sel=sel_t, sample=False)["mean"]  # (nb,W,|sel|)
                buf.index_add_(0, ii, pred * bm.index_select(0, kk)[:, :, None].to(dt))
            acc.index_copy_(2, sel_t, buf)
        acc = (acc / cover).double().cpu().numpy()
        for j, s in enumerate(st):
            out[s : s + W] += tri[:, None] * acc[j]
            wsum[s : s + W] += tri
    return out[:T] / wsum[:T, None]


def no_tf32():

    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def rolling_predict(
    model,
    Xin,
    hidden0,
    device,
    subsets,
    W=1024,
    stride=512,
    block=128,
    block_stride=64,
    batch=64,
    max_rows=MAX_ROWS,
):
    """ghat (T,C) float64 scaled. Xin (T,C) scaled with NaN where unavailable; hidden0 (T,C) bool always hidden (M);
    subsets (C,) from color_subsets. `model` may be a list (ensemble: predictions averaged)."""
    no_tf32()
    ms = _models(model)
    assert int(ms[0].W) == int(W), "window length must match the model"
    x, vis, T, C, Wm = _prep(ms[0], Xin, hidden0)
    g = sum(
        _rolling_one(m, x, vis, T, C, Wm, device, subsets, stride, block, block_stride, batch, max_rows)
        for m in ms
    )
    _release(device)
    return g / len(ms)


@torch.inference_mode()
def _recon_one(model, x, vis, T, C, W, device, stride, batch, max_rows):
    dev = torch.device(device)
    model.eval()
    dt = _dtype(model)
    Tp = x.shape[0]
    starts = _starts(Tp, W, stride)
    tri = _tri(W)
    eff = max(1, min(int(batch), max_rows // max(C, 1)))
    xt = torch.from_numpy(x).to(dev, dt)
    vt = torch.from_numpy(vis).to(dev)
    out = np.zeros((Tp, C))
    wsum = np.zeros(Tp)
    for a in range(0, len(starts), eff):
        st = starts[a : a + eff]
        idx = torch.as_tensor(np.asarray(st)[:, None] + np.arange(W)[None], device=dev)
        pred = model(xt[idx], vt[idx], sample=False)["mean"].double().cpu().numpy()
        for j, s in enumerate(st):
            out[s : s + W] += tri[:, None] * pred[j]
            wsum[s : s + W] += tri
    return out[:T] / wsum[:T, None]


def recon_predict(model, Xin, hidden0, device, W=1024, stride=512, batch=64, max_rows=MAX_ROWS):

    ms = _models(model)
    assert int(ms[0].W) == int(W)
    x, vis, T, C, Wm = _prep(ms[0], Xin, hidden0)
    g = sum(_recon_one(m, x, vis, T, C, Wm, device, stride, batch, max_rows) for m in ms)
    _release(device)
    return g / len(ms)


def _release(device):
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------------------------
def _wmedian(v, w):
    o = np.argsort(v, kind="stable")
    v, w = v[o], w[o]
    cw = np.cumsum(w)
    return float(v[np.searchsorted(cw, 0.5 * cw[-1])])


def _mad(v, w=None):
    if v.size == 0:
        return np.nan
    if w is None:
        return 1.4826 * float(np.median(np.abs(v - np.median(v))))
    w = np.maximum(np.asarray(w, float), 0)
    if w.sum() <= 0:
        return _mad(v)
    return 1.4826 * _wmedian(np.abs(v - _wmedian(v, w)), w)


def _runs(m):
    """contiguous True runs of a 1-D bool array -> list of (s, e_excl)"""
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def residual_stats(r, cells, w=None, fallback=None, min_cells=MIN_CELLS, nperseg=256):
    """Per-channel residual statistics on `cells` (validation-anchor cells):
      sigma   1.4826 MAD of r (weighted median / MAD when w (T,C) is given)
      phi     AR(1) least-squares coefficient sum r_t r_{t-1} / sum r_{t-1}^2 over pairs with both t, t-1 in cells
              (contiguous runs only), clipped to [0, 0.95] (negative phi is not whitened)
      sigma_w 1.4826 MAD of u_t = r_t - phi r_{t-1} on the same pairs (falls back to sigma if no pair)
      Pg      (C, nperseg//2+1) Welch PSD (scipy density scaling, fs = 1, Hann, 50% overlap, constant detrend) pooled
              over the anchor runs: runs >= nperseg contribute their segments; if they hold < 2 segments in total the
              channel's anchor runs are concatenated (nperseg = min(256, n), nfft = 256 so the grid is always 129 bins).
    Channels with fewer than `min_cells` cells use `fallback` (T,C) bool instead (e.g. all observed cells of the fold);
    fallback=None -> the cells where r != 0 (r is 0 at unobserved cells by the caller's convention).
    Returns (sigma (C,), phi (C,), sigma_w (C,), Pg (C, 129)); channels with no usable cell get sigma = sigma_w = NaN,
    phi = 0, Pg = 0."""
    r = np.asarray(r, np.float64)
    cells = np.asarray(cells, bool)
    T, C = r.shape
    nf = nperseg // 2 + 1
    sig, phi, sigw = np.full(C, np.nan), np.zeros(C), np.full(C, np.nan)
    Pg = np.zeros((C, nf))
    for c in range(C):
        m = cells[:, c] & np.isfinite(r[:, c])
        if m.sum() < min_cells:
            fb = (r[:, c] != 0) if fallback is None else np.asarray(fallback, bool)[:, c]
            m = fb & np.isfinite(r[:, c])
        if not m.any():
            continue
        rc = r[:, c]
        wc = None if w is None else np.asarray(w, float)[:, c]
        sig[c] = _mad(rc[m], None if wc is None else wc[m])
        pair = m[1:] & m[:-1]
        if pair.sum() >= 2:
            a, b = rc[1:][pair], rc[:-1][pair]
            pw = np.ones_like(a) if wc is None else np.maximum(wc[1:][pair], 0)
            den = float(np.sum(pw * b * b))
            ph = float(np.sum(pw * a * b)) / den if den > 0 else 0.0
            phi[c] = min(max(ph, 0.0), PHI_MAX)
            sigw[c] = _mad(a - phi[c] * b, None if wc is None else pw)
        else:
            sigw[c] = sig[c]
        runs = _runs(m)
        acc, nseg = np.zeros(nf), 0
        for s, e in runs:
            n = e - s
            if n >= nperseg:
                k = 1 + (n - nperseg) // (nperseg // 2)
                _, P = welch(rc[s:e], nperseg=nperseg, noverlap=nperseg // 2)
                acc += k * P
                nseg += k
        if nseg >= 2:
            Pg[c] = acc / nseg
        else:
            v = np.concatenate([rc[s:e] for s, e in runs])
            if v.size >= 8:
                L = min(nperseg, v.size)
                _, P = welch(v, nperseg=L, noverlap=L // 2, nfft=nperseg)
                Pg[c] = P
    return sig, phi, sigw, Pg
