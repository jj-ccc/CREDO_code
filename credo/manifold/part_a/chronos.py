"""CREDO A4: Chronos-2 bidirectional conditional forecasting (spec 'A4 Chronos-2 双向条件预测' and the Chronos-2 table of
'VLM 与 Chronos-2 的接口'). Frozen amazon/chronos-2 weights, no fine-tuning, no network.

bidirectional(ctx, device, model_path=MODEL_PATH, max_ctx=2048, max_pred=512, max_cov=8, batch=None, segments=None) -> dict
  dev    (T,C) float64  d = (x - q50) / ((q95 - q05) / 3.29) on observed cells of processed, certain segments; NaN elsewhere
  Xtilde (T,C) float64  q50 on the cells of certain processed segments of isolated channels, and of certain missing runs
                        longer than 24 (any channel); NaN elsewhere
  q05, q50, q95 (T,C) float32  merged quantiles on every processed segment, uncertain ones included (A6 plot bands); NaN
                        elsewhere
  info   dict(n_segments, n_susp, n_missing_runs, n_uncertain, n_single_direction, n_skipped, n_tasks, n_forward,
              seconds, seconds_per_segment, setup_seconds (model load on first call, covariate refill, task list),
              seconds_per_segment_ex_setup, gpu_peak_mib, batch_rows, precision, segments = int64 (N, 6) rows
              (c, start, end_excl, kind 0 = suspicious / 1 = missing run, n_directions, uncertain))
  `segments` (optional, tests / timing samples): list of (c, start, end_excl, kind) replacing the default list.

Segments: ctx.susp (A3: runs of observed cells with pi < 0.5, gaps <= 4 merged) + per-channel runs of missing cells longer
  than 24 (from ~ctx.obs).
Target: channel c in scaled units; the context is the observed X with missing cells filled by X0 (R0). The target values
  inside the segment are never shown to the model.
Covariates: the other channels of c's group and its 3 partners, ranked by |R[c, j]| (ties -> lower index), at most max_cov.
  Values: observed cells with pi >= 0.5 are kept, every other cell (pi < 0.5 or missing) is set missing and refilled by R0
  (linear interpolation between the kept cells, nearest kept value at the edges). (X0 itself equals the dirty value on
  observed suspicious cells, so 'replace by X0' would be a no-op there; the spec says 'set missing, fill with R0'.)
  Given to Chronos-2 as known future covariates: past values over the context window, future values over the chunk.
Forward: context = up to max_ctx steps left of the segment; prediction length min(L, max_pred); a longer segment is
  predicted in consecutive chunks of max_pred steps, chunk k+1's context = the left context continued by the q50 of chunks
  0..k (the observed values inside a suspicious segment are what is in doubt, so they are never used as context),
  truncated to the last max_ctx steps. Covariates always carry their (cleaned) values over the same time range.
Backward: the same on the time-reversed series (context = up to max_ctx steps right of the segment).
Merge: forward weight w_i = (L - i) / (L + 1), i = 0..L-1 (= d_right / (d_left + d_right), d = steps to the nearest context
  cell on each side: the cell next to the left context trusts the forward forecast most), backward weight 1 - w_i; q05, q50,
  q95 are each combined linearly. A side with fewer than MIN_CTX context steps is not run (series edge) and the other side
  is used alone (if neither side has MIN_CTX steps, the longer non-empty side is used; an all-missing channel is skipped).
Uncertain: both directions run and |q50_fwd - q50_bwd| > q95 - q05 (merged band) on more than half of the segment's cells
  -> no dev and no Xtilde for that segment (its bands are kept for plots; counted in info['n_uncertain']).
Model call: Chronos2Pipeline.from_pretrained(model_path, device_map=device). Tasks are batched in the layout of
  chronos2.dataset.Chronos2Dataset (one group id per task = target row + covariate rows, group attention only inside a task;
  context left-padded with NaN; future_covariates NaN on the target row) and passed to pipe.model(...) exactly as
  Chronos2Pipeline._predict_step does: pipe.predict requires one call per covariate schema, the direct call lets tasks with
  different covariate counts share one batch. max_pred <= 1024 (= 64 output patches x 16), so each chunk is one forward pass
  (no autoregressive quantile unrolling inside Chronos). Quantile levels 0.05 / 0.5 / 0.95 are native model outputs.
  Checked: for one task the direct call equals pipe.predict_quantiles(dict inputs) exactly (max |diff| 0.0, fp32).
Speed: one task = 1 + n_cov rows of 2048 / 16 + 1 + ceil(chunk / 16) tokens; cost is ~fixed per row (context dominates), so
  time ~ number of segments x 2 directions x rows. Batches of AUTO_ROWS rows, tasks sorted by chunk length; precision 'tf32'
  by default (see bidirectional).
Determinism: seeds.reset(run_id, 'part_a.chronos', 0), cudnn deterministic, deterministic algorithms (warn only); inference
  has no sampling and the task order / batch composition is a deterministic function of the segment list.
"""

import math
import time

import os
import numpy as np

from .. import seeds
from .lfdr import _runs

MODEL_PATH = os.environ.get("CREDO_CHRONOS", "amazon/chronos-2")
QUANTILES = (0.05, 0.5, 0.95)
Z90 = 3.29  # q95 - q05 of a standard normal
MIN_CTX = 32  # fewer context steps on a side -> that side is not run (series edge)
MISS_MIN = 24  # missing runs longer than this are processed
PATCH = 16  # Chronos-2 input / output patch size
AUTO_ROWS = 128  # rows per forward pass: Chronos-2 group attention runs over the whole batch axis
# (O(rows^2) mask), rows/s is best at 64-128; ~1.9-2.4 GB peak in fp32 / tf32
EPS = 1e-6

_PIPES = {}


# ----------------------------------------------------------------------------------------------------------- helpers
def load_pipeline(model_path=MODEL_PATH, device="cuda:0", bf16=False):
    """frozen Chronos2Pipeline, cached per (path, device, dtype)"""
    key = (str(model_path), str(device), bool(bf16))
    if key not in _PIPES:
        import torch
        from chronos import Chronos2Pipeline

        kw = dict(torch_dtype=torch.bfloat16) if bf16 else {}
        pipe = Chronos2Pipeline.from_pretrained(model_path, device_map=str(device), **kw)
        pipe.model.eval()
        for p in pipe.model.parameters():
            p.requires_grad_(False)
        _PIPES[key] = pipe
    return _PIPES[key]


def candidate_segments(ctx, min_missing=MISS_MIN):
    """[(c, s, e_excl, kind)]: kind 0 = A3 suspicious segment (ctx.susp), 1 = missing run longer than min_missing"""
    segs = [(int(c), int(s), int(e), 0) for c, s, e in (ctx.susp or [])]
    for c in range(ctx.C):
        s, e = _runs(np.ascontiguousarray(~ctx.obs[:, c]))
        k = (e - s) > min_missing
        segs.extend((c, int(a), int(b), 1) for a, b in zip(s[k], e[k]))
    return segs


def covariate_values(ctx, thr=0.5):
    """(T, C) float32: observed cells with pi >= thr kept, all other cells refilled by R0 (linear interpolation between kept
    cells, nearest kept value at the edges); a channel without kept cells falls back to X0"""
    T, C = ctx.X.shape
    keep = ctx.obs & (ctx.pi >= thr)
    Xc = np.empty((T, C), np.float32)
    t = np.arange(T)
    for c in range(C):
        m = keep[:, c]
        if m.all():
            Xc[:, c] = ctx.X[:, c]
        elif m.any():
            Xc[:, c] = np.interp(t, t[m], ctx.X[m, c])
        else:
            Xc[:, c] = ctx.X0[:, c]
    return Xc


def select_covariates(ctx, c, max_cov=8):
    """other channels of c's group + its partners, ranked by |R[c, j]| (ties -> lower index), at most max_cov"""
    cand = {int(j) for j in ctx.groups[int(ctx.group[c])]} | {int(j) for j in ctx.partners[c] if j >= 0}
    cand.discard(int(c))
    return sorted(cand, key=lambda j: (-abs(float(ctx.R[c, j])), j))[:max_cov]


def merge_weights(L):
    """forward weight of cell i = 0..L-1: (L - i) / (L + 1); backward weight = 1 - forward weight"""
    i = np.arange(L, dtype=np.float64)
    return (L - i) / (L + 1.0)


def merge_directions(Pf, Pb):
    """Pf, Pb: (L, 3) quantiles (q05, q50, q95) in original time order, either may be None.
    -> (Q (L, 3) float64, uncertain bool, frac of cells where the two medians disagree by more than the merged band)
    """
    if Pb is None:
        return np.asarray(Pf, np.float64), False, 0.0
    if Pf is None:
        return np.asarray(Pb, np.float64), False, 0.0
    Pf = np.asarray(Pf, np.float64)
    Pb = np.asarray(Pb, np.float64)
    w = merge_weights(len(Pf))[:, None]
    Q = w * Pf + (1.0 - w) * Pb
    frac = float(np.mean(np.abs(Pf[:, 1] - Pb[:, 1]) > (Q[:, 2] - Q[:, 0])))
    return Q, frac > 0.5, frac


# ------------------------------------------------------------------------------------------------------------- model
def _forward(pipe, tasks, data, qidx, preds, k, P, max_ctx, covs):
    """one batched forward pass for chunk k of the given tasks; writes the chunk's quantiles into preds[task]"""
    import torch

    lay = []
    n_rows, cmax, hmax = 0, 1, 1
    for j, d, c, s, e in tasks:
        a = s + k * P
        b = min(a + P, e)
        clen = min(max_ctx, a)
        lay.append((j, d, c, s, a, b, clen, n_rows))
        n_rows += 1 + len(covs[c])
        cmax, hmax = max(cmax, clen), max(hmax, b - a)
    nop = math.ceil(hmax / PATCH)
    ctx_arr = np.full((n_rows, cmax), np.nan, np.float32)
    fut = np.full((n_rows, nop * PATCH), np.nan, np.float32)
    gid = np.empty(n_rows, np.int64)
    tgt_rows = np.empty(len(lay), np.int64)
    for g, (j, d, c, s, a, b, clen, r0) in enumerate(lay):
        Xt, Xc = data[d]  # channel-major (C, T) in direction time
        cv = covs[c]
        r1 = r0 + 1 + len(cv)
        gid[r0:r1] = g
        tgt_rows[g] = r0
        lo = a - clen
        row = ctx_arr[r0, cmax - clen :]
        row[:] = Xt[c, lo:a]
        if a > s:  # continuation: q50 of the earlier chunks replaces the segment
            m = min(a - s, clen)
            row[clen - m :] = preds[(j, d)][a - s - m : a - s, 1]
        if cv:
            ctx_arr[r0 + 1 : r1, cmax - clen :] = Xc[cv, lo:a]
            fut[r0 + 1 : r1, : b - a] = Xc[cv, a:b]
    dev = pipe.model.device
    with torch.inference_mode():
        out = pipe.model(
            context=torch.from_numpy(ctx_arr).to(dev),
            group_ids=torch.from_numpy(gid).to(dev),
            future_covariates=torch.from_numpy(fut).to(dev),
            num_output_patches=nop,
        )
        q = (
            out.quantile_preds[torch.from_numpy(tgt_rows).to(dev)][:, qidx, :].float().cpu().numpy()
        )  # (n, 3, H)
    q = np.sort(q, axis=1)  # no quantile crossing (else a negative band)
    for g, (j, d, c, s, a, b, clen, r0) in enumerate(lay):
        preds[(j, d)][a - s : b - s] = q[g, :, : b - a].T


# --------------------------------------------------------------------------------------------------------------- API
def bidirectional(
    ctx,
    device,
    model_path=MODEL_PATH,
    max_ctx=2048,
    max_pred=512,
    max_cov=8,
    batch=None,
    segments=None,
    precision="fp32",
):
    """A4 (see module docstring). device: 'cuda:0' / 'cpu' / torch.device. batch: rows (target + covariate series) per
    forward pass, None -> AUTO_ROWS. precision: 'tf32' (default; fp32 weights, TF32 matmuls, |dq| ~1e-4 vs fp32, 1.7x
    faster), 'fp32', or 'bf16' (bf16 weights, |dq| ~2% of the band, 2.4x faster). The global TF32 flags are restored.
    """
    import torch

    t0 = time.time()
    seeds.reset(ctx.run_id, "part_a.chronos", 0)
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    tf32_old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = precision == "tf32"
    try:
        return _run(ctx, device, model_path, max_ctx, max_pred, max_cov, batch, segments, precision, t0)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32_old


def _run(ctx, device, model_path, max_ctx, max_pred, max_cov, batch, segments, precision, t0):
    import torch

    pipe = load_pipeline(model_path, device, bf16=precision == "bf16")
    cuda = pipe.model.device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(pipe.model.device)
    mq = [float(x) for x in pipe.quantiles]
    qidx = [int(np.argmin(np.abs(np.asarray(mq) - q))) for q in QUANTILES]
    assert np.allclose([mq[i] for i in qidx], QUANTILES), "model lacks the 0.05 / 0.5 / 0.95 quantiles"
    T, C = ctx.T, ctx.C
    max_pred = int(min(max_pred, pipe.model_prediction_length))
    rows_cap = int(batch) if batch else AUTO_ROWS

    segs = (
        candidate_segments(ctx) if segments is None else [tuple(int(v) for v in sg) for sg in segments]
    )
    Xt = np.ascontiguousarray(np.where(ctx.obs, ctx.X, ctx.X0).T, dtype=np.float32)  # (C, T)
    Xc = np.ascontiguousarray(covariate_values(ctx).T)  # (C, T)
    data = ((Xt, Xc), (np.ascontiguousarray(Xt[:, ::-1]), np.ascontiguousarray(Xc[:, ::-1])))
    del Xt, Xc
    covs = [select_covariates(ctx, c, max_cov) for c in range(C)]

    # tasks in direction coordinates: (seg id, direction 0 fwd / 1 bwd, c, s', e'); backward s' = T - e, e' = T - s
    tasks, dirs_of = [], []
    for j, (c, s, e, kind) in enumerate(segs):
        sides = [(0, s, e), (1, T - e, T - s)]  # context length on a side = its s'
        ok = [sd for sd in sides if sd[1] >= MIN_CTX]
        if not ok:
            best = max(sides, key=lambda sd: sd[1])
            ok = [best] if best[1] > 0 else []
        dirs_of.append(tuple(sd[0] for sd in ok))
        tasks.extend((j, d, c, s2, e2) for d, s2, e2 in ok)
    preds = {(j, d): np.empty((e2 - s2, 3), np.float32) for (j, d, c, s2, e2) in tasks}
    t_setup = time.time() - t0

    n_fwd = 0
    rows_of = lambda tk: 1 + len(covs[tk[2]])  # noqa: E731
    k = 0
    while True:
        act = [tk for tk in tasks if tk[4] - tk[3] > k * max_pred]
        if not act:
            break
        # homogeneous batches: sort by chunk length then context length (descending), deterministic tie-break
        act.sort(
            key=lambda tk: (
                -min(max_pred, tk[4] - tk[3] - k * max_pred),
                -min(max_ctx, tk[3] + k * max_pred),
                tk[0],
                tk[1],
            )
        )
        i = 0
        while i < len(act):
            n, r = 0, 0
            while i + n < len(act) and (n == 0 or r + rows_of(act[i + n]) <= rows_cap):
                r += rows_of(act[i + n])
                n += 1
            _forward(pipe, act[i : i + n], data, qidx, preds, k, max_pred, max_ctx, covs)
            n_fwd += 1
            i += n
        k += 1

    dev = np.full((T, C), np.nan)
    Xtilde = np.full((T, C), np.nan)
    q05 = np.full((T, C), np.nan, np.float32)
    q50 = np.full((T, C), np.nan, np.float32)
    q95 = np.full((T, C), np.nan, np.float32)
    rec = np.zeros((len(segs), 6), np.int64)
    n_unc = n_single = n_skip = 0
    for j, (c, s, e, kind) in enumerate(segs):
        dj = dirs_of[j]
        rec[j, :4] = (c, s, e, kind)
        rec[j, 4] = len(dj)
        if not dj:
            n_skip += 1
            continue
        Pf = preds[(j, 0)] if 0 in dj else None
        Pb = preds[(j, 1)][::-1] if 1 in dj else None
        Q, unc, _ = merge_directions(Pf, Pb)
        n_single += len(dj) == 1
        q05[s:e, c], q50[s:e, c], q95[s:e, c] = Q[:, 0], Q[:, 1], Q[:, 2]
        if unc:
            n_unc += 1
            rec[j, 5] = 1
            continue
        o = ctx.obs[s:e, c]
        if o.any():
            sc = np.maximum((Q[:, 2] - Q[:, 0]) / Z90, EPS)
            dev[s:e, c] = np.where(o, (ctx.X[s:e, c] - Q[:, 1]) / sc, np.nan)
        if kind == 1 or bool(ctx.isolated[c]):
            Xtilde[s:e, c] = Q[:, 1]

    secs = time.time() - t0
    n_proc = len(segs) - n_skip
    info = dict(
        n_segments=int(n_proc),
        n_susp=int(sum(sg[3] == 0 for sg in segs)),
        n_missing_runs=int(sum(sg[3] == 1 for sg in segs)),
        n_uncertain=int(n_unc),
        n_single_direction=int(n_single),
        n_skipped=int(n_skip),
        n_tasks=len(tasks),
        n_forward=int(n_fwd),
        n_rows=int(sum(rows_of(tk) * math.ceil((tk[4] - tk[3]) / max_pred) for tk in tasks)),
        batch_rows=int(rows_cap),
        precision=precision,
        seconds=round(secs, 3),
        seconds_per_segment=float(secs / max(n_proc, 1)),
        setup_seconds=round(t_setup, 3),
        seconds_per_segment_ex_setup=float((secs - t_setup) / max(n_proc, 1)),
        gpu_peak_mib=int(torch.cuda.max_memory_reserved(pipe.model.device) / 2**20) if cuda else 0,
        segments=rec,
    )
    if isinstance(getattr(ctx, "meta", None), dict):
        ctx.meta["chronos"] = {k2: v for k2, v in info.items() if k2 != "segments"}
    return dict(dev=dev, Xtilde=Xtilde, q05=q05, q50=q50, q95=q95, info=info)
