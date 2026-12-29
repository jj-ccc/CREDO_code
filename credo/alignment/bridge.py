"""Paired distributional Chronos-2 estimates for observed gaps, without labels."""

import sys, json, time
from pathlib import Path
import numpy as np
import torch


from credo.manifold.part_a import chronos
from credo.manifold.pipeline import run_id_of
from credo.manifold import seeds
from credo.proposals.repair import runs, spread
from credo.learners.spectrum import linear


def gaps(x, base, row):
    mask = ~np.isfinite(x)
    if row:
        mask = np.broadcast_to(np.any(x != base, 1)[:, None], x.shape)
    return mask


def links(values, scale, k):
    if not k:
        return np.empty((values.shape[1], 0), int)
    z = values / scale
    v = z - np.median(z, axis=0)
    d = np.diff(v, axis=0)

    def corr(a):
        c = np.nan_to_num(np.corrcoef(a.clip(-3, 3).T))
        np.fill_diagonal(c, 0.0)
        return abs(c)

    similarity = corr(v) + 1.5 * corr(d)
    np.fill_diagonal(similarity, -1.0)
    return np.argsort(-similarity, axis=1)[:, :k]


def samples(hide, max_len):
    segments = [(c, a, b) for c in range(hide.shape[1]) for a, b in runs(hide[:, c]) if b - a <= max_len]
    return sorted(segments, key=lambda p: ((p[2] - p[1] - 1) // 16, p[0], p[1]))


def quantile_summary(pipe, inputs, future, group, idx, horizon):
    raw = pipe.model(
        context=torch.as_tensor(inputs, device="cuda"),
        group_ids=torch.as_tensor(group, device="cuda"),
        future_covariates=torch.as_tensor(future, device="cuda"),
        num_output_patches=horizon,
    )
    pred = raw.quantile_preds[torch.as_tensor(idx, device="cuda")].float()
    levels = np.asarray(pipe.quantiles, np.float32)
    w = np.diff(np.r_[0.0, 0.5 * (levels[:-1] + levels[1:]), 1.0])
    weight = torch.as_tensor(w, device="cuda", dtype=torch.float32)
    pred = torch.sort(pred, 1).values

    def q(p):
        return pred[:, int(np.argmin(abs(levels - p)))]

    mean = (pred * weight[None, :, None]).sum(1)
    return torch.stack([q(0.05), q(0.5), q(0.95), mean, q(0.75) - q(0.25)], -1).cpu().numpy()


@torch.inference_mode()
def forecast(pipe, batches, signals, covs, cfg):
    ctx = cfg["history"]
    q = 1 + covs.shape[1]
    n = q * len(batches)
    horizon = (max(b - a for c, a, b in batches) + 15) // 16
    outputs = np.empty((sum(b - a for c, a, b in batches), 2, 5), np.float32)
    for direction in (0, 1):
        inp = np.full((n, ctx), np.nan, np.float32)
        future = np.full((n, horizon * 16), np.nan, np.float32)
        live = np.zeros(len(batches), bool)
        for j, (c, a, b) in enumerate(batches):
            series, peer = signals[direction]
            if direction:
                a, b = series.shape[1] - b, series.shape[1] - a
            width = min(a, ctx)
            offset = j * q
            if width:
                inp[offset, -width:] = series[c, a - width : a]
                live[j] = np.isfinite(inp[offset]).sum() >= min(24, width)
                if q > 1:
                    inp[offset + 1 : offset + q, -width:] = peer[covs[c], a - width : a]
                    future[offset + 1 : offset + q, : b - a] = peer[covs[c], a:b]
            if not live[j]:
                inp[offset, -1] = 0.0
        values = quantile_summary(
            pipe,
            inp,
            future,
            np.repeat(np.arange(len(batches)), q),
            np.arange(0, n, q),
            horizon,
        )
        offset = 0
        for j, (c, a, b) in enumerate(batches):
            span = b - a
            v = values[j, :span]
            outputs[offset : offset + span, direction, :] = v[::-1] if direction else v
            if not live[j]:
                outputs[offset : offset + span, direction, :] = np.nan
            offset += span
    return outputs


def evaluate(work):
    cfg = json.loads((work / "config.json").read_text())
    target = Path(cfg["folder"])
    x = np.load(work / "dirty.npy")
    base = np.load(cfg["base"])
    hide = gaps(x, base, cfg["row"])
    segments = samples(hide, 256)
    val = np.where(hide, np.nan, x)
    central = np.nanmedian(val, 0)
    scale = spread(val)
    z = (x - central) / scale
    prior = (base - central) / scale
    if cfg.get("native"):
        series = np.where(hide, np.nan, z)
    elif cfg.get("raw"):
        series = linear(np.where(hide, np.nan, z))
    else:
        series = prior
    covs = links(base, scale, cfg["cov"])
    signals = [
        (
            np.ascontiguousarray(s.T, dtype=np.float32),
            np.ascontiguousarray(p.T, dtype=np.float32),
        )
        for s, p in [(series, prior), (series[::-1], prior[::-1])]
    ]
    seeds.reset(run_id_of(x), "part_a.chronos", 0)
    pipe = chronos.load_pipeline(device="cuda:0", bf16=True)
    batch = max(1, cfg["batch"] // (1 + covs.shape[1]))
    groups = 20 * batch
    print(
        time.strftime("%F %T"),
        len(segments),
        "intervals",
        cfg["history"],
        cfg["cov"],
        "batch",
        batch,
        flush=True,
    )
    saved = []
    for j in range(0, len(segments), groups):
        dst = target / f"block_{j:07d}.npy"
        saved.append(dst)
        if dst.exists():
            continue
        blocks = []
        for i in range(j, min(j + groups, len(segments)), batch):
            blocks.append(forecast(pipe, segments[i : i + batch], signals, covs, cfg))
        part = target / "working.npy"
        np.save(part, np.concatenate(blocks))
        part.replace(dst)
        print(
            time.strftime("%F %T"),
            min(j + groups, len(segments)),
            len(segments),
            torch.cuda.max_memory_allocated() // 2**20,
            flush=True,
        )
    results = np.concatenate([np.load(f) for f in saved]) if saved else np.empty((0, 2, 5), np.float32)
    tmp = target / "working.npz"
    np.savez(
        tmp,
        estimates=results,
        segments=np.array(segments, dtype=int).reshape(-1, 3),
        center=central,
        scale=scale,
    )
    tmp.replace(target / "pred.npz")


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
