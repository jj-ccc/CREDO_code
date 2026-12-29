"""Multi-resolution masked variational autoencoder for conditional CREDO proposals.

Each temporal fold learns from disjoint blocks. Each prediction explicitly hides
the target measurements. Calibration and combination happen in a separate stage.
"""

from pathlib import Path
import json, time, sys, os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


from credo.proposals.repair import Evidence, runs
from credo.manifold.part_c2 import selfcheck_common as sc
from credo.manifold.pipeline import run_id_of


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.conv = nn.Conv1d(width, 2 * width, 3, padding=dilation, dilation=dilation)
        self.proj = nn.Conv1d(width, width, 1)
        self.norm = nn.GroupNorm(8, width)

    def forward(self, x):
        a, b = self.conv(self.norm(x)).chunk(2, 1)
        return x + self.proj(F.silu(a) * torch.sigmoid(b))


class MaskedVAE(nn.Module):
    def __init__(self, c, width=96, latent=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(c * 2, width, 1),
            *[Block(width, d) for d in [1, 2, 4, 8, 16, 32, 1]],
            nn.Conv1d(width, latent * 2, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(latent, width, 1),
            Block(width, 1),
            Block(width, 2),
            nn.Conv1d(width, c, 1),
        )

    def forward(self, x, visible):
        u = torch.cat((x * visible, visible.float()), dim=-1).transpose(1, 2)
        mu, logvar = self.encoder(u).chunk(2, 1)
        if self.training:
            lv = logvar.float().clamp(-10, 3)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
            kl = 0.5 * (lv.exp() - 1 - lv + mu.float().square()).mean()
        else:
            z = mu
            kl = None
        return self.decoder(z).transpose(1, 2), kl


def masks(batch, length, channels, device, row):
    def rand(*shape):
        return torch.rand(*shape, device=device)

    point = rand(batch, length, channels) < 0.075
    full = rand(batch, 1, channels) < 0.065
    times = torch.arange(length, device=device)[None, :, None]
    sizes = 2.0 ** torch.randint(2, 8, (batch, 1, channels), device=device)
    center = rand(batch, 1, channels) * length
    blocks = abs(times - center) < sizes
    # Used for both individual missing values and corruption affecting simultaneous rows.
    dropout = rand(batch, length, 1) < (0.18 if row else 0.04)
    return point | full | blocks | dropout


def save(obj, dst):
    tmp = dst.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(dst)


def train_fold(x, visible, confidence, trn, cfg, folder, k, innovation_scale=None, factory=None):
    seed = cfg["seed"] + k
    torch.manual_seed(seed)
    dev = x.device
    model = (
        MaskedVAE(x.shape[1], cfg["width"])
        if factory is None
        else factory(innovation_scale, cfg["width"])
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.002, fused=True)
    W = cfg["length"]
    B = cfg["batch"]
    n = cfg["steps"]
    dst = folder / f"fold{k}.pt"
    start = 0
    if dst.exists():
        state = torch.load(dst, map_location=dev, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        torch.cuda.set_rng_state(state["rng"].cpu())
    ids = torch.as_tensor(trn, device=dev)
    time_ids = torch.arange(W, device=dev)
    model.train()
    for i in range(start, n):
        idx = ids[torch.randint(0, len(ids), (B,), device=dev), None] + time_ids
        tgt = x[idx]
        obs = visible[idx]
        hidden = masks(B, W, x.shape[1], dev, cfg["row"])
        weight = confidence[idx] * hidden * obs
        lr = cfg["lr"] * min(1.0, (i + 1) / 80) * (0.08 + 0.92 * np.cos(np.pi * i / (2 * n)) ** 2)
        opt.param_groups[0]["lr"] = float(lr)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred, kl = model(tgt, obs & ~hidden)
        dif = pred.float() - tgt
        if innovation_scale is not None:
            e = dif / innovation_scale
            loss = (9 * (torch.sqrt(1 + e.square() / 9) - 1) * weight).sum() / weight.sum().clamp_min(
                1
            ) + cfg["beta"] * kl
        else:
            loss = (torch.sqrt(dif.square() + 0.05**2) * weight).sum() / weight.sum().clamp_min(
                1
            ) + cfg["beta"] * kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (i + 1) % 400 == 0 or i + 1 == n:
            print(
                time.strftime("%F %T"),
                "fold",
                k,
                "step",
                i + 1,
                "loss",
                round(loss.item(), 6),
                flush=True,
            )
            save(
                dict(
                    step=i + 1,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    rng=torch.cuda.get_rng_state(),
                ),
                dst,
            )
    return model.eval()


def eval_masks(ev, base, obs, mask_tr, row):
    T, C = obs.shape
    # Out-of-sample validation holes are generated only with the common benchmark-independent seeder.
    val = np.zeros_like(obs)
    for f in sc.plan(ev.x, mask_tr, "hole", run_id_of(ev.x) + "|mvae", n_per=32):
        val[f.s : f.e, f.c] = True
    if row:
        hide = ((ev.x != base) & obs).any(1)
        val_rows = np.zeros(T, bool)
        for f in sc.plan(ev.x, mask_tr, "hole", run_id_of(ev.x) + "|rows", n_per=25):
            if f.e - f.s <= 3:
                val_rows[f.s : f.e] = True
        return dict(
            repair=np.broadcast_to(hide[:, None], obs.shape).copy(),
            cal=np.broadcast_to((val_rows | hide)[:, None], obs.shape).copy(),
        )
    flat = np.zeros_like(obs)
    for c in range(C):
        for a, b in runs(np.diff(ev.x[:, c]) == 0):
            if b - a >= 7:
                flat[a : b + 1, c] = True
    changes = obs & (abs(ev.x - base) > 0.08 * ev.s)
    return dict(repair=changes | flat, flat=flat, cal=val, missing=np.zeros_like(obs))


@torch.inference_mode()
def fold_predict(net, x, visible, splits, k, cfg, outputs, types):
    W = cfg["length"]
    T, C = x.shape
    device = x.device
    centers = np.flatnonzero(splits == k)
    starts = np.unique(np.clip((centers // (W // 2)) * (W // 2) - W // 4, 0, T - W))
    starts = np.unique(np.r_[starts, np.clip([centers[0] - W // 4, centers[-1] - 3 * W // 4], 0, T - W)])
    tri = np.maximum(0.02, 1 - abs(np.linspace(-1, 1, W)))

    # Continuous masks roll across window boundaries so all views hide the same samples.
    def single(h):
        out = np.zeros((T, C))
        den = np.zeros(T)
        ok = visible & ~torch.as_tensor(h, device=device)
        for j in range(0, len(starts), 64):
            ids = starts[j : j + 64, None] + np.arange(W)
            idx = torch.as_tensor(ids, device=device)
            v = net(x[idx], ok[idx])[0].float().cpu().numpy()
            for rows, pred in zip(ids, v):
                out[rows] += pred * tri[:, None]
                den[rows] += tri
        return (out / np.maximum(0.01, den[:, None]))[centers]

    for name, mask in types.items():
        outputs[name][centers] = single(mask)
    if not cfg["row"]:
        for name, width, n in [("point", 1, 6), ("block", 48, 4), ("long", 192, 5)]:
            codes = (np.arange(T)[:, None] // width + np.arange(C)[None, :]) % n
            vals = np.zeros((len(centers), C))
            for i in range(n):
                mask = codes == i
                pred = single(mask)
                vals[mask[centers]] = pred[mask[centers]]
            outputs[name][centers] = vals


def run(work):
    cfg = json.loads((work / "config.json").read_text())
    folder = Path(cfg["folder"])
    art = Path(cfg["art"])
    x = np.load(work / "dirty.npy")
    base = np.load(next(art.glob("repaired_centred_*.npy")))
    ev = Evidence(x, art)
    obs = np.isfinite(x)
    T, C = x.shape
    with np.load(art / "state_r2s.npz") as f:
        pi = f["pi1"]
    judges = np.load(art / "v6_judges.npz")
    trusted = sc.trusted_mask(x, pi, np.zeros_like(obs), judges.get("lfdr_J3"), ev.mask)
    # Original VAE outliers and Chronos-2 disagreement are downweighted only during fitting.
    conf = np.clip(pi, 0.10, 1.0) * np.where(judges["lfdr_J3"] < 0.5, 0.45, 1.0)
    conf *= np.where(abs(x - base) > ev.s * 0.15, 0.35, 1)
    conf = np.nan_to_num(conf, nan=0.15)
    amp = ev.s
    z = np.nan_to_num((x - ev.m) / amp).clip(-9, 9)
    xx = torch.as_tensor(z, device="cuda", dtype=torch.float32)
    vis = torch.as_tensor(obs, device="cuda")
    weight = torch.as_tensor(conf, device="cuda", dtype=torch.float32)
    W = cfg["length"]
    seg = min(2048, T // 5)
    splits = np.arange(T) // seg % 2
    types = eval_masks(ev, base, obs, trusted, cfg["row"])
    output = {
        k: np.zeros_like(z) for k in list(types) + ([] if cfg["row"] else ["point", "block", "long"])
    }
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    for k in (0, 1):
        trn = np.flatnonzero((splits[: T - W + 1] != k) & (splits[W - 1 :] != k))
        model = train_fold(xx, vis, weight, trn, cfg, folder, k)
        fold_predict(model, xx, vis, splits, k, cfg, output, types)
    raw = {key: (v * amp + ev.m).astype("float32") for key, v in output.items()}
    raw["holdout"] = types["cal"] & obs & (~types["repair"] if cfg["row"] else True)
    dst = folder / "pred.npz"
    path = folder / "working.npz"
    np.savez(path, **raw)
    path.replace(dst)
    print("saved", dst, "peak", torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
