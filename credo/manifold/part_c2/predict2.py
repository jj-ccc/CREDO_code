import numpy as np
import torch

from ..part_c.predict import MAX_ROWS, _dtype, _models, _prep, _release, _starts, _tri


def phase_masks(W, period=4):
    bm = np.zeros((period, W), bool)
    for k in range(period):
        bm[k, k::period] = True
    return bm, 1


@torch.inference_mode()
def _masked_one(model, x, vis, T, C, W, device, subsets, stride, bm_np, cover, batch, max_rows):
    dev = torch.device(device)
    model.eval()
    dt = _dtype(model)
    Tp = x.shape[0]
    starts = _starts(Tp, W, stride)
    tri = _tri(W)
    n_pos = bm_np.shape[0]
    bm = torch.from_numpy(bm_np).to(dev)
    subsets = np.asarray(subsets, np.int64)
    sel_list = [
        s for s in (np.flatnonzero(subsets == s) for s in range(int(subsets.max()) + 1)) if s.size
    ]
    eff = max(1, min(int(batch), max_rows // max(C, 1)))
    n_w = max(1, eff // n_pos)
    xt = torch.from_numpy(x).to(dev, dt)
    vt = torch.from_numpy(vis).to(dev)
    out = np.zeros((Tp, C))
    wsum = np.zeros(Tp)
    for a in range(0, len(starts), n_w):
        st = starts[a : a + n_w]
        idx = torch.as_tensor(np.asarray(st)[:, None] + np.arange(W)[None], device=dev)
        xw, vw = xt[idx], vt[idx]
        nw = len(st)
        acc = torch.zeros(nw, W, C, dtype=dt, device=dev)
        items_i = np.repeat(np.arange(nw), n_pos)
        items_k = np.tile(np.arange(n_pos), nw)
        for sel in sel_list:
            sel_t = torch.as_tensor(sel, device=dev)
            cm = torch.zeros(C, dtype=torch.bool, device=dev)
            cm[sel_t] = True
            hide = bm[:, :, None] & cm[None, None, :]
            buf = torch.zeros(nw, W, len(sel), dtype=dt, device=dev)
            for b0 in range(0, len(items_i), eff):
                ii = torch.as_tensor(items_i[b0 : b0 + eff], device=dev)
                kk = torch.as_tensor(items_k[b0 : b0 + eff], device=dev)
                xb = xw.index_select(0, ii)
                vb = vw.index_select(0, ii) & ~hide.index_select(0, kk)
                pred = model(xb, vb, chan_sel=sel_t, sample=False)["mean"]
                buf.index_add_(0, ii, pred * bm.index_select(0, kk)[:, :, None].to(dt))
            acc.index_copy_(2, sel_t, buf)
        acc = (acc / cover).double().cpu().numpy()
        for j, s in enumerate(st):
            out[s : s + W] += tri[:, None] * acc[j]
            wsum[s : s + W] += tri
    return out[:T] / wsum[:T, None]


def local_predict(
    model, Xin, hidden0, device, subsets, W=1024, stride=512, period=4, batch=64, max_rows=MAX_ROWS
):
    """g_loc (T,C) float64 scaled; same conventions as part_c.predict.rolling_predict (model may be a list -> averaged)"""
    from ..part_c.predict import no_tf32

    no_tf32()
    ms = _models(model)
    x, vis, T, C, Wm = _prep(ms[0], Xin, hidden0)
    bm, cover = phase_masks(Wm, period)
    g = sum(
        _masked_one(m, x, vis, T, C, Wm, device, subsets, stride, bm, cover, batch, max_rows) for m in ms
    )
    _release(device)
    return g / len(ms)
