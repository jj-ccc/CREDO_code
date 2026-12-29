import argparse
import fcntl
import glob
import json
import math
import os
import socket
import sys
import time
import traceback

import numpy as np

BENCH = "."
DATA_ROOT = "."
ARTS = {}
WORK = "."
VERSION = "credo"
MARGIN = 4  # J3 context margin (cells) on both sides of a candidate region
ROW_Z, ROW_SHARE = 4.0, 0.5
J3_CTX, J3_PREC, J3_BATCH = 512, "tf32", 256
DEC_MIN, GAP = 4, 16  # J7: >= DEC_MIN decoy cells per side; holes packed in one pass >= GAP cells apart
MAX_ROWS = (
    2048  # (window x channel) sequences per VAE forward call (Part C: 4096; halved for card sharing)
)
NU = 3.0  # frozen v3 null_t_nu
SHRINK = 50.0
MIN_FIT = 50
Z_CAP = 37.0
EPS = 1e-12


# ------------------------------------------------------------------------------------------------------------- paths
def state_dir(rel, split):
    return os.path.join(BENCH, "manifold")


def seg_file(rel, split):
    return str(next(__import__("pathlib").Path(BENCH, "scan").glob("segments_centred_*.json")))


def judges_path(rel, split):
    return os.path.join(ARTS[split], "judges", rel, "judges.npz")


# --------------------------------------------------------------------------------------------------------- cell data
class Cell:
    """dirty data + method preprocessing (prep.prepare, v28 types, grouping) + saved round-2 state"""

    def __init__(self, rel, split):
        from .. import prep
        from ..part_a import channels

        t0 = time.time()
        self.rel, self.split = rel, split
        d = os.path.join(DATA_ROOT, rel)
        dirty = np.load(os.path.join(d, "dirty.npy"))
        ts = np.load(os.path.join(d, "ts.npy"))
        ctx, _ = prep.prepare(dirty, ts, f"v41_judges_gpu:{rel}", {}, with_rpca=False)
        ctx.ctype, ctx.levels = channels.channel_types(ctx, rule="v28")
        ctx.group, ctx.groups, ctx.isolated, ctx.partners = channels.grouping(ctx)
        self.ctx = ctx
        self.T, self.C = ctx.T, ctx.C
        self.sdir = state_dir(rel, split)
        st = np.load(os.path.join(self.sdir, "state_r2s.npz"))
        self.M1 = np.asarray(st["M1"], bool)
        self.g_blk, self.g_loc = st["g_blk"], st["g_loc"]
        ctx.pi = np.asarray(st["pi1"], np.float64)
        assert self.M1.shape == (self.T, self.C), (self.M1.shape, self.T, self.C)
        self.t_load = time.time() - t0

    def models(self, device):
        import torch
        from ..part_b import hvae

        ms = []
        for k in (1, 2):
            margs = json.load(open(os.path.join(self.sdir, f"model_r2_seed{k}_args.json")))
            sd = torch.load(os.path.join(self.sdir, f"model_r2_seed{k}.pt"), map_location=device)
            ms.append(hvae.build_from_state(sd, **margs).to(device).eval())
        return ms


def _robust_z(R, ok):
    """per-channel (R - median) / (1.4826 MAD) over ok cells (std, then 1 when 0); NaN where R is NaN"""
    T, C = R.shape
    z = np.full((T, C), np.nan)
    for c in range(C):
        v = R[ok[:, c], c]
        v = v[np.isfinite(v)]
        if v.size < 3:
            continue
        m = np.median(v)
        s = 1.4826 * np.median(np.abs(v - m))
        if not s > 0:
            s = float(np.std(v)) or 1.0
        z[:, c] = (R[:, c] - m) / s
    return z


def _runs(mask):
    """start, end_excl of the True runs of a 1-D bool array"""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def candidates(cell, zj2=None):
    """-> (regions [(c, s, e)] sorted longest first, info). v3 segments + whole-row candidates (see module docstring)"""
    T, C = cell.T, cell.C
    sf = seg_file(cell.rel, cell.split)
    S = json.load(open(sf))
    regs = {(int(x["c"]), int(x["s"]), int(x["e"])) for x in S if int(x["e"]) > int(x["s"])}
    n_v3 = len(regs)
    X, obs = cell.ctx.X, cell.ctx.obs
    ok = obs & ~cell.M1
    with np.errstate(invalid="ignore"):
        z1 = np.fmax(np.abs(_robust_z(X - cell.g_blk, ok)), np.abs(_robust_z(X - cell.g_loc, ok)))
        hit = obs & (z1 > ROW_Z)
        if zj2 is not None and zj2.shape == (T, C):
            hit |= np.nan_to_num(zj2, nan=-np.inf) > ROW_Z
    rows = hit.sum(1) >= ROW_SHARE * C
    rs, re_ = _runs(rows)
    for a, b in zip(rs.tolist(), re_.tolist()):
        for c in range(C):
            regs.add((c, a, b))
    out = sorted(regs, key=lambda r: (-(r[2] - r[1]), r[0], r[1]))
    return out, dict(
        seg_file=os.path.relpath(sf, BENCH),
        n_v3_regions=n_v3,
        n_row_runs=int(rs.size),
        n_rows=int(rows.sum()),
        row_rule="J1+J2" if zj2 is not None else "J1",
        n_regions=len(out),
    )


# ------------------------------------------------------------------------------------------------------------- J3
def run_j3(cell, regs, device):
    from ..part_a import chronos as A4

    T, C = cell.T, cell.C
    tasks = sorted(
        {(c, max(0, s - MARGIN), min(T, e + MARGIN)) for c, s, e in regs},
        key=lambda r: (-(r[2] - r[1]), r[0], r[1]),
    )
    cell.ctx.meta = {}
    out = A4.bidirectional(
        cell.ctx,
        device,
        max_ctx=J3_CTX,
        max_cov=0,
        batch=J3_BATCH,
        segments=[(c, s, e, 0) for c, s, e in tasks],
        precision=J3_PREC,
    )
    z = np.asarray(out["dev"], np.float64)
    hidden = np.zeros((T, C), bool)
    for c, s, e in tasks:
        hidden[s:e, c] = True
    info = {k: v for k, v in out["info"].items() if k != "segments"}
    info.update(
        n_tasks_regions=len(tasks),
        cells_hidden=int((hidden & cell.ctx.obs).sum()),
        cells_evaluated=int(np.isfinite(z).sum()),
        max_ctx=J3_CTX,
        precision=J3_PREC,
        margin=MARGIN,
    )
    return z, info


# ------------------------------------------------------------------------------------------------------------- J7
def _holes(regs, T):
    """unique holes (c, a, b) + per region (main hole index, [decoy hole indices]). Decoys: same length L as the region,
    m = max(1, ceil(DEC_MIN / L)) per side, D = GAP visible cells apart (left: [s - k (L + D), s - k (L + D) + L),
    right: [e + D + (k - 1)(L + D), ... + L)), clipped to the series, dropped when empty"""
    key, holes, own = {}, [], []

    def add(c, a, b):
        k = (c, a, b)
        if k not in key:
            key[k] = len(holes)
            holes.append(k)
        return key[k]

    for c, s, e in regs:
        L = e - s
        mi = add(c, s, e)
        dec = []
        m = max(1, -(-DEC_MIN // L))
        for k in range(1, m + 1):
            a = s - k * (L + GAP)
            if a + L > 0:
                dec.append(add(c, max(0, a), a + L))
            a = e + GAP + (k - 1) * (L + GAP)
            if a < T:
                dec.append(add(c, a, min(T, a + L)))
        own.append((mi, dec))
    return holes, own


def _plan_passes(T, holes, W, subsets):
    """-> (packed passes, single passes); a pass = (ws, sel tuple, [hole indices])"""
    from ..part_c.predict import _starts

    C = len(subsets)
    Tp = max(T, W)
    starts = np.asarray(_starts(Tp, W, W // 2))
    cen = starts + W / 2.0
    sub_ch = {}
    for c in range(C):
        sub_ch.setdefault(int(subsets[c]), []).append(c)
    bucket = {}  # (wi, subset) -> [(c, a, b, h)]
    singles = []
    for h, (c, a, b) in enumerate(holes):
        if b - a <= W // 2:
            wi = int(np.argmin(np.abs(cen - 0.5 * (a + b))))
            placed = False
            for w2 in (wi, wi - 1, wi + 1):
                if 0 <= w2 < len(starts) and starts[w2] <= a and b <= starts[w2] + W:
                    bucket.setdefault((w2, int(subsets[c])), []).append((c, a, b, h))
                    placed = True
                    break
            if placed:
                continue
        if b - a <= W:  # own centred window
            wss = [int(np.clip((a + b) // 2 - W // 2, 0, Tp - W))]
        else:  # C0-like cover of [a, b), stride W/2, triangular merge
            wss, k = [], 0
            while True:
                ws = int(np.clip(a - W // 4 + k * (W // 2), 0, Tp - W))
                if not wss or ws != wss[-1]:
                    wss.append(ws)
                if ws + 3 * W // 4 >= b or ws == Tp - W:
                    break
                k += 1
        for ws in wss:
            singles.append((ws, (c,), [h]))
    packed = []
    for (wi, k), items in sorted(bucket.items()):
        items.sort(key=lambda t: (t[1], t[0], t[2]))
        last = {}  # channel -> last end per layer
        layers = []
        for c, a, b, h in items:
            ends = last.setdefault(c, [])
            for p, le in enumerate(ends):
                if a >= le + GAP:
                    ends[p] = b
                    break
            else:
                ends.append(b)
                p = len(ends) - 1
            while len(layers) <= p:
                layers.append([])
            layers[p].append(h)
        for lay in layers:
            packed.append((int(starts[wi]), tuple(sub_ch[k]), lay))
    return packed, singles


def _forward_passes(models, cell, passes, holes, W, device, acc, wacc, tri):
    """every pass with every model: hide the pass's holes on their channels (plus M1 / NaN), keep the decoder mean on the
    hidden hole cells; acc[h] += prediction (x triangular weight where a long hole is cut by its windows), wacc[h] weights
    """
    import torch
    from ..part_c.predict import _dtype

    T, C = cell.T, cell.C
    X, obs = cell.ctx.X, cell.ctx.obs
    vis = obs & np.isfinite(X) & ~cell.M1
    x = np.where(vis, X, 0.0)
    if T < W:
        x = np.concatenate([x, np.zeros((W - T, C))], 0)
        vis = np.concatenate([vis, np.zeros((W - T, C), bool)], 0)
    dev = torch.device(device)
    nb = max(1, MAX_ROWS // max(C, 1))
    by_sel = {}
    for p in passes:
        by_sel.setdefault(p[1], []).append(p)
    for m in models:
        dt = _dtype(m)
        xt = torch.from_numpy(x).to(dev, dt)
        vt = torch.from_numpy(vis).to(dev)
        for sel, plist in by_sel.items():
            sel_t = torch.as_tensor(sel, device=dev)
            pos = {c: i for i, c in enumerate(sel)}
            for b0 in range(0, len(plist), nb):
                chunk = plist[b0 : b0 + nb]
                wst = np.asarray([p[0] for p in chunk])
                hide = np.zeros((len(chunk), W, C), bool)
                for i, (ws, _, hs) in enumerate(chunk):
                    for h in hs:
                        c, a, b = holes[h]
                        hide[i, max(a, ws) - ws : min(b, ws + W) - ws, c] = True
                idx = torch.as_tensor(wst[:, None] + np.arange(W)[None], device=dev)
                with torch.inference_mode():
                    vb = vt[idx] & ~torch.from_numpy(hide).to(dev)
                    pred = m(xt[idx], vb, chan_sel=sel_t, sample=False)["mean"].double().cpu().numpy()
                for i, (ws, _, hs) in enumerate(chunk):
                    for h in hs:
                        c, a, b = holes[h]
                        lo, hi = max(a, ws), min(b, ws + W)
                        g = pred[i, lo - ws : hi - ws, pos[c]]
                        if lo == a and hi == b:
                            acc[h] += g
                            wacc[h] += 1.0
                        else:
                            w = tri[lo - ws : hi - ws]
                            acc[h][lo - a : hi - a] += w * g
                            wacc[h][lo - a : hi - a] += w
        del xt, vt
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def run_j7(cell, regs, device):
    """-> (z per region (n,), spans [(c, s, e)], info); see module docstring"""
    import torch
    from scipy.special import fdtr, fdtrc, ndtri
    from ..part_c.predict import color_subsets, no_tf32, _tri

    no_tf32()
    torch.backends.cudnn.deterministic = True
    t0 = time.time()
    models = cell.models(device)
    W = int(models[0].W)
    T, C = cell.T, cell.C
    subsets = color_subsets(cell.ctx.partners, C)
    holes, own = _holes(regs, T)
    packed, singles = _plan_passes(T, holes, W, subsets)
    acc = [np.zeros(b - a) for (c, a, b) in holes]
    wacc = [np.zeros(b - a) for (c, a, b) in holes]
    t_plan = time.time() - t0
    _forward_passes(models, cell, packed + singles, holes, W, device, acc, wacc, _tri(W))
    t_fwd = time.time() - t0 - t_plan
    X, obs, M1 = cell.ctx.X, cell.ctx.obs, cell.M1
    nh = len(holes)
    E = np.full(nh, np.nan)  # mean r^2 over the hole's usable cells
    N = np.zeros(nh)
    is_dec = np.zeros(nh, bool)
    for mi, dec in own:
        is_dec[dec] = True
    is_main = np.zeros(nh, bool)
    is_main[[mi for mi, _ in own]] = True
    lag_num = np.zeros(C)
    lag_den = np.zeros(C)
    for h, (c, a, b) in enumerate(holes):
        g = np.where(wacc[h] > 0, acc[h] / np.maximum(wacc[h], EPS), np.nan)
        r = X[a:b, c] - g
        o = obs[a:b, c] & np.isfinite(r)
        if is_dec[h] and not is_main[h]:
            o &= ~M1[a:b, c]  # decoys: reference cells outside the unavailable set
            pr = o[1:] & o[:-1]
            lag_num[c] += float(np.sum(r[1:][pr] * r[:-1][pr]))
            lag_den[c] += float(np.sum(r[o] ** 2))
        N[h] = o.sum()
        if N[h]:
            E[h] = float(np.mean(r[o] ** 2))
    rho = np.clip(np.where(lag_den > 0, lag_num / np.maximum(lag_den, EPS), 0.0), 0.0, 0.95)
    n = len(regs)
    ch = np.array([r[0] for r in regs], np.int64)
    E_in = np.array([E[mi] for mi, _ in own])
    n_in = np.array([N[mi] for mi, _ in own])
    n_fl = np.array([float(sum(N[d] for d in dec)) for _, dec in own])
    E_fl = np.array(
        [
            float(sum(E[d] * N[d] for d in dec if N[d]) / nf) if nf else np.nan
            for (_, dec), nf in zip(own, n_fl)
        ]
    )
    good_fl = n_fl >= 4
    med_fl = np.full(C, np.nan)
    for c in range(C):
        v = E_fl[(ch == c) & good_fl]
        if v.size:
            med_fl[c] = np.median(v)
    Efl = np.where(good_fl, E_fl, med_fl[ch])
    fac = (1 - rho[ch] ** 2) / (1 + rho[ch] ** 2)
    d_in = np.maximum(1.0, n_in * fac)
    d_fl = np.where(good_fl, np.maximum(1.0, n_fl * fac), 50.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        R = E_in / np.maximum(Efl, EPS)
        up = fdtrc(d_in, d_fl, R)
        lo = fdtr(d_in, d_fl, R)
        zs = np.where(up < 0.5, -ndtri(np.maximum(up, 1e-300)), ndtri(np.maximum(lo, 1e-300)))
    zs = np.clip(zs, -Z_CAP, Z_CAP)
    zs[~(np.isfinite(R) & (n_in > 0))] = np.nan
    info = dict(
        n_regions=n,
        n_holes=nh,
        n_packed_passes=len(packed),
        n_single_passes=len(singles),
        n_models=len(models),
        W=W,
        n_subsets=int(subsets.max()) + 1,
        n_fl_fallback=int(np.sum(~good_fl & (n_in > 0))),
        rho_median=float(np.median(rho)),
        seconds_plan=round(t_plan, 2),
        seconds_forward=round(t_fwd, 2),
        n_nan=int(np.sum(~np.isfinite(zs))),
        dec_min=DEC_MIN,
        gap=GAP,
        logR_median=float(np.nanmedian(np.log(R))) if np.isfinite(R).any() else None,
    )
    del models
    return zs, list(regs), info


def regions_to_cells(vals, regs, obs, T, C):
    """per-region values -> (T, C) on the observed cells of [s, e) (regs longest first: shortest containing region wins)"""
    out = np.full((T, C), np.nan)
    for j, (c, s, e) in enumerate(regs):
        v = vals[j]
        if np.isfinite(v):
            out[s:e, c] = v
    out[~obs] = np.nan
    return out


# ------------------------------------------------------------------------------------------------------------ lfdr
def _tq(q, nu):
    from ..part_c2.null import _t_ppf

    return _t_ppf(np.asarray(q, np.float64), nu)


def _match(v, qs, nu):
    """(delta, sigma) of v ~ delta + sigma T_nu by least squares of the empirical quantiles on the t quantiles"""
    Q = np.quantile(v, qs)
    tq = _tq(qs, nu)
    A = np.vstack([np.ones_like(tq), tq]).T
    d, s = np.linalg.lstsq(A, Q, rcond=None)[0]
    if not s > 0:
        s = float(np.std(v)) or 1.0
    return float(d), float(s)


def h1_lfdr_equiv(z, chan, side, nu=NU, shrink=SHRINK):
    """this module's H1-recipe lfdr (see module docstring). z (n,) finite, chan (n,) int -> (lfdr (n,), pi0, info)"""
    from ..part_c2.null import _kde_grid, _lfdr_from_grid, _t_lcdf, _t_logpdf

    z = np.asarray(z, np.float64)
    chan = np.asarray(chan, np.int64)
    n = z.size
    info = dict(n=int(n), side=side, nu=float(nu), impl="gpu.h1_lfdr_equiv")
    if n < MIN_FIT:
        u = z
        pi0 = 1.0
        info.update(method="theoretical")
        nu_use = math.inf
    else:
        qs = (0.25, 0.5, 0.75) if side == "two" else (0.10, 0.25, 0.40)
        d_all, s_all = _match(z, qs, nu)
        dc = np.full(chan.max() + 1, d_all)
        sc = np.full(chan.max() + 1, s_all)
        nc = np.bincount(chan, minlength=chan.max() + 1)
        for c in np.flatnonzero(nc >= 8):
            d_c, s_c = _match(z[chan == c], qs, nu)
            w = nc[c] / (nc[c] + shrink)
            dc[c] = w * d_c + (1 - w) * d_all
            sc[c] = w * s_c + (1 - w) * s_all
        u = (z - dc[chan]) / sc[chan]
        nu_use = nu
        if side == "two":
            a, b = _tq(0.25, nu), _tq(0.75, nu)
            nb = np.sum((u >= a) & (u <= b))
            mass = float(np.exp(_t_lcdf(b, nu)) - np.exp(_t_lcdf(a, nu)))
            pi0 = float(min(1.0, (nb / n) / max(mass, 1e-300)))
        else:
            pi0 = float(min(1.0, np.sum(u <= 0) / (0.5 * n)))
        info.update(
            method="t_match",
            delta_cell=d_all,
            sigma_cell=s_all,
            sigma_ch_med=float(np.median(sc[nc > 0])),
            n_channels=int(np.sum(nc > 0)),
        )
    pi0 = max(pi0, 1e-6)
    if side == "two":
        au = np.abs(u)
        g, f = _kde_grid(au, au.size, reflect=True)
        lf0 = math.log(2.0 * pi0) + _t_logpdf(g, nu_use)
        lf = _lfdr_from_grid(g, f, lf0, au, g >= 0)
    else:
        g, f = _kde_grid(u, u.size, reflect=False)
        lf0 = math.log(pi0) + _t_logpdf(g, nu_use)
        lf = _lfdr_from_grid(g, f, lf0, u, g > 0)
        lf[u <= 0] = 1.0
    info["pi0"] = pi0
    return lf, pi0, info


def judge_lfdr(Z, side):
    """H1-recipe lfdr of a (n, C) evidence matrix (NaN = not evaluated): the CPU judges' cpu.cell_lfdr (one implementation
    for every judge; side 'two' or 'upper'), fallback h1_lfdr_equiv. -> (lfdr like Z, fitted pi0, info)
    """
    from ..part_c2 import null as N

    Z = np.asarray(Z, np.float64)
    try:
        from . import cpu

        lf, info = cpu.cell_lfdr(Z, side)
        info = dict(info, impl="cpu.cell_lfdr", cpu_version=getattr(cpu, "VERSION", None))
        pi0_fit = float(info.get("c0", np.nan))
    except Exception as e:  # noqa: BLE001
        ev = np.isfinite(Z)
        cc = np.broadcast_to(np.arange(Z.shape[1])[None], Z.shape)
        lf = np.full(Z.shape, np.nan)
        lf1, pi0_fit, info = h1_lfdr_equiv(Z[ev], cc[ev], "two" if side == "two" else "one")
        lf[ev] = lf1
        info["cpu_import_error"] = repr(e)[:200]
    info["h1_cell_lfdr_present"] = hasattr(N, "h1_cell_lfdr")
    return lf, pi0_fit, info


def j3_lfdr(z3):
    """J3 lfdr: part_c2.null.h1_cell_lfdr (H1 agent; side 'two', nu 3 = frozen v3 null_t_nu, shrink 50) on the (T, C) z
    (NaN = not evaluated); pi0 = its pi0_cell (mean lfdr over evaluated cells). Fallback judge_lfdr 'two' if absent.
    """
    from ..part_c2 import null as N

    if hasattr(N, "h1_cell_lfdr"):
        lf, pi0, info = N.h1_cell_lfdr(
            z3, chan_index=None, side="two", nu=3, shrink=SHRINK, return_info=True
        )
        return lf, float(pi0), dict(info, impl="null.h1_cell_lfdr")
    lf, _, info = judge_lfdr(z3, "two")
    ev = np.isfinite(lf)
    return lf, float(np.mean(lf[ev])) if ev.any() else 1.0, info


def _bucket_matrix(vals, ch, C):
    """region values of one length group -> (n_max, C) matrix, one column per channel (NaN padding) + index map"""
    cnt = np.bincount(ch, minlength=C)
    M = np.full((max(1, int(cnt.max()) if cnt.size else 1), C), np.nan)
    pos = np.zeros(len(vals), np.int64)
    k = np.zeros(C, np.int64)
    for i, c in enumerate(ch):
        pos[i] = k[c]
        M[k[c], c] = vals[i]
        k[c] += 1
    return M, pos


def region_lfdr(zs, regs, C):
    """J7: lfdr per region, null fitted per length group (null.LEN_EDGES buckets merged to >= 200 regions by
    null._merge_buckets, as the H1 / N1 nulls of J1), per channel within the group (cpu.cell_lfdr 'upper')
    """
    from ..part_c2 import null as N

    L = np.array([e - s for c, s, e in regs], np.int64)
    ch = np.array([c for c, s, e in regs], np.int64)
    fin = np.isfinite(zs)
    lf = np.full(len(regs), np.nan)
    bk = N.length_bucket(L)
    groups = N._merge_buckets(np.bincount(bk[fin], minlength=len(N.BUCKETS)))
    infos = []
    for g in groups:
        idx = np.flatnonzero(fin & np.isin(bk, g))
        if not idx.size:
            continue
        M, pos = _bucket_matrix(zs[idx], ch[idx], C)
        lfm, pi0g, inf = judge_lfdr(M, "upper")
        lf[idx] = lfm[pos, ch[idx]]
        infos.append(
            dict(
                buckets=[N.BUCKETS[b] for b in g],
                n=int(idx.size),
                pi0_fit=pi0g,
                impl=inf.get("impl"),
                delta_cell=inf.get("delta_cell"),
                sigma_cell=inf.get("sigma_cell"),
            )
        )
    return lf, infos


# ------------------------------------------------------------------------------------------------------------ cache
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def write_judges(rel, split, upd, meta_upd):
    """merge upd (dict of arrays) into judges.npz (read-modify-write under the lock convention of cpu.update_npz:
    fcntl.flock on <path>.lock; temp file + os.replace); meta['gpu'] updated with meta_upd, other keys untouched
    """
    p = judges_path(rel, split)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".lock", "a+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            cur = {}
            if os.path.exists(p):
                with np.load(p, allow_pickle=False) as f:
                    cur = {k: f[k] for k in f.files}
            meta = {}
            if "meta" in cur:
                try:
                    meta = json.loads(str(cur["meta"]))
                except Exception:  # noqa: BLE001
                    meta = {"_unparsed": str(cur["meta"])}
            cur.update(upd)
            meta.setdefault("gpu", {}).update(_jsonable(meta_upd))
            cur["meta"] = np.array(json.dumps(meta, default=str))
            tmp = f"{p}.tmp{os.getpid()}"
            with open(tmp, "wb") as fh:
                np.savez_compressed(fh, **cur)
            os.replace(tmp, p)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def read_key(rel, split, key):
    p = judges_path(rel, split)
    if not os.path.exists(p):
        return None
    try:
        with np.load(p, allow_pickle=False) as f:
            return f[key] if key in f.files else None
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------------------------------------------------ driver
def process_part(rel, split, k, n, device):

    t0 = time.time()
    cell = Cell(rel, split)
    regs, cinfo = candidates(cell, None)
    regs = [r for r in regs if r[0] % n == k]
    z3, i3 = run_j3(cell, regs, device)
    t3 = time.time() - t0
    zs, regs7, i7 = run_j7(cell, regs, device)
    d = os.path.join(WORK, "parts", f"{split}__{_flat(rel)}")
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f".part_{k}_of_{n}.tmp{os.getpid()}.npz")
    np.savez(
        tmp,
        z3=np.where(cell.ctx.obs, z3, np.nan).astype(np.float32),
        regs=np.asarray(regs7, np.int64).reshape(-1, 3),
        zs=zs,
        info=np.array(
            json.dumps(
                _jsonable(
                    dict(
                        J3=i3,
                        J7=i7,
                        candidates=cinfo,
                        t_j3=t3,
                        seconds=time.time() - t0,
                        host=socket.gethostname(),
                    )
                )
            )
        ),
    )
    os.replace(tmp, os.path.join(d, f"part_{k}_of_{n}.npz"))
    _log(f"part {k}/{n} {split} {rel} regions {len(regs)} {time.time() - t0:.0f}s")
    return merge_parts(rel, split, n, cell)


def merge_parts(rel, split, n, cell=None):
    d = os.path.join(WORK, "parts", f"{split}__{_flat(rel)}")
    fs = [os.path.join(d, f"part_{k}_of_{n}.npz") for k in range(n)]
    if not all(os.path.exists(f) for f in fs):
        return None
    with open(os.path.join(d, "merge.lock"), "a+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        key = f"{split}__{_flat(rel)}"
        ddir = os.path.join(WORK, "done", "both")
        if os.path.exists(
            os.path.join(ddir, key + ".json")
        ):  # the whole-cell run (or an earlier merge) won the race
            _log(f"merge skipped {split} {rel}: done record exists")
            return None
        cell = cell or Cell(rel, split)
        T, C = cell.T, cell.C
        obs = cell.ctx.obs
        z3 = np.full((T, C), np.nan)
        regs, zs, infos = [], [], []
        for f in fs:
            with np.load(f, allow_pickle=False) as P:
                m = np.isfinite(P["z3"])
                z3[m] = P["z3"][m]
                regs += [tuple(int(v) for v in r) for r in P["regs"]]
                zs.append(P["zs"])
                infos.append(json.loads(str(P["info"])))
        zs = np.concatenate(zs)
        o = sorted(range(len(regs)), key=lambda j: (-(regs[j][2] - regs[j][1]), regs[j][0], regs[j][1]))
        regs = [regs[j] for j in o]
        zs = zs[o]
        ev = np.isfinite(z3)
        L3, pi03, li3 = j3_lfdr(z3)
        lf_r, ginfo = region_lfdr(zs, regs, C)
        z7 = regions_to_cells(zs, regs, obs, T, C)
        L7 = regions_to_cells(lf_r, regs, obs, T, C)
        ev7 = np.isfinite(z7) & np.isfinite(L7)
        z7[~ev7] = np.nan
        L7[~ev7] = np.nan
        pi07 = float(np.mean(L7[ev7])) if ev7.any() else 1.0
        upd = dict(
            z_J3=z3.astype(np.float32),
            lfdr_J3=L3.astype(np.float32),
            pi0_J3=np.float32(pi03),
            side_J3=np.array("two"),
            z_J7=z7.astype(np.float32),
            lfdr_J7=L7.astype(np.float32),
            pi0_J7=np.float32(pi07),
            side_J7=np.array("one"),
        )
        fin = np.isfinite(lf_r)
        sec = max(i["seconds"] for i in infos)
        rec = dict(
            rel=rel,
            split=split,
            T=T,
            C=C,
            host="split",
            device=f"{n} parts",
            version=VERSION,
            split_parts=n,
            candidates=dict(infos[0]["candidates"], n_regions=len(regs)),
            created=time.strftime("%F %T"),
            J3=dict(
                n_tasks=sum(i["J3"]["n_tasks"] for i in infos),
                n_uncertain=sum(i["J3"]["n_uncertain"] for i in infos),
                n_segments=sum(i["J3"]["n_segments"] for i in infos),
                lfdr=li3,
                pi0=pi03,
                seconds=max(i["t_j3"] for i in infos),
                coverage=float(ev.sum() / max(obs.sum(), 1)),
                n_eval=int(ev.sum()),
                frac_lfdr_lt_05=float(np.mean(L3[ev] < 0.5)) if ev.any() else 0.0,
            ),
            J7=dict(
                n_regions=len(regs),
                n_holes=sum(i["J7"]["n_holes"] for i in infos),
                lfdr_groups=ginfo,
                pi0=pi07,
                seconds=max(i["seconds"] - i["t_j3"] for i in infos),
                coverage=float(ev7.sum() / max(obs.sum(), 1)),
                n_eval=int(ev7.sum()),
                frac_regions_lfdr_lt_05=float(np.mean(lf_r[fin] < 0.5)) if fin.any() else 0.0,
                frac_lfdr_lt_05=float(np.mean(L7[ev7] < 0.5)) if ev7.any() else 0.0,
            ),
            seconds=sec,
            part_seconds=[round(i["seconds"], 1) for i in infos],
        )
        write_judges(
            rel,
            split,
            upd,
            {
                "J3": rec["J3"],
                "J7": rec["J7"],
                "candidates": rec["candidates"],
                "version": VERSION,
                "split_parts": n,
            },
        )
        os.makedirs(ddir, exist_ok=True)
        with open(os.path.join(ddir, key + ".json.tmp"), "w") as f:
            json.dump(_jsonable(rec), f, indent=1)
        os.replace(os.path.join(ddir, key + ".json.tmp"), os.path.join(ddir, key + ".json"))
        _log(
            f"merged {n} parts {split} {rel} J3 cov {rec['J3']['coverage']:.3f} J7 cov {rec['J7']['coverage']:.3f} "
            f"max part {sec:.0f}s"
        )
        return rec


def _flat(rel):
    return rel.replace("/", "__")


def _log(msg):
    os.makedirs(WORK, exist_ok=True)
    line = f"[{time.strftime('%F %T')}] {socket.gethostname()}:{os.getpid()} {msg}"
    print(line, flush=True)
    with open(os.path.join(WORK, "worker.log"), "a") as f:
        f.write(line + "\n")
