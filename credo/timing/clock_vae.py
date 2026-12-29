"""A latent consistency test for a proposed local adjustment to a sensor clock."""

import numpy as np
from pathlib import Path
import sys, math, time, json


import torch
from torch import nn
from torch.nn import functional as F
from credo.learners.masked import Block, save


def build(bank, info, k):
    # Each batch entry contains the delivered signal and independent peer estimates.
    b, w, _ = bank.shape
    u, ok = bank[:, :, 0], bank[:, :, 1]
    device = u.device
    t = torch.arange(w, device=device)[None, :]
    q = (t + k[:, None]).clamp(0, w - 1)
    shifted = lambda v: v.gather(1, q)
    step = info[:, 0, None]
    period = info[:, 1, None].long()
    d = k[:, None].abs()

    def around(v, lag):
        return v.gather(1, (t + lag).clamp(0, w - 1))

    def diff(v):
        return F.pad(v[:, 1:] - v[:, :-1], (1, 0))

    def delta(v):
        return torch.asinh(v / step).clip(-5.0, 5.0)

    def avg(v, n):
        return F.avg_pool1d(v[:, None], n, 1, n // 2, count_include_pad=False)[:, 0]

    def span(v):
        accum = F.pad(torch.cumsum(v, 1), (1, 0))
        a = accum.gather(1, (t + d).clamp(0, w))
        e = accum.gather(1, (t - d + 1).clamp(0, w))
        return (a - accum[:, :-1]) / d, (accum[:, 1:] - e) / d

    v = delta(diff(u))
    change = shifted(u) - u
    z = delta(change)
    fl = avg(abs(v), 25)
    slow = delta(u - avg(u, 45))
    smooth = delta(diff(avg(u, 5)))
    activity = abs(v) - fl
    s = shifted(v)
    features = [
        step.log().clip(-5.0, 2.0),
        torch.sign(k[:, None]).float(),
        d.float().log(),
        d.float() / period,
        *[info[:, j, None] for j in range(2, info.shape[1])],
        ok,
        shifted(ok),
        v,
        s,
        s - v,
        abs(v),
        abs(s),
        z,
        torch.asinh(change),
        slow,
        shifted(slow),
        smooth,
        shifted(smooth),
        fl,
        shifted(fl),
        activity,
        shifted(activity),
    ]
    # A phase boundary is informative only when the two sides have structure.
    for view in (torch.tanh(4 * z).square(), abs(z), v.square(), (v - s).abs()):
        features.extend(span(view))
    for lag in (period, -period, 2 * period, -2 * period):
        ref = around(v, lag)
        features.extend([v * ref, abs(v - ref), abs(s - ref), abs(shifted(ref) - v)])
    # Compare the two hypotheses to independent references, including magnitudes.
    for j, obs in enumerate([v, smooth, slow, v, activity]):
        other = bank[:, :, 2 + j]
        alt = shifted(obs)
        features.extend(
            [
                other,
                obs * other,
                alt * other,
                (alt - obs) * other,
                (abs(alt - other) - abs(obs - other)),
            ]
        )
    return torch.stack([a.expand(b, w) for a in features], 1).clip(-8.0, 8.0)


class Clock(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(dim, width, 1),
            *[Block(width, h) for h in [1, 2, 4, 8, 1, 2, 8, 16, 32, 64, 2]],
            nn.Conv1d(width, width, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(width // 2, width, 1),
            *[Block(width, h) for h in [1, 4, 16, 8, 2]],
            nn.GroupNorm(8, width),
            nn.Conv1d(width, 1, 1),
        )

    def forward(self, inputs):
        mu, lv = self.encoder(inputs).chunk(2, 1)
        kl = 0.0
        if self.training:
            mu = mu.float()
            lv = lv.float().clip(-10.0, 2.0)
            kl = 0.5 * (mu.square() + lv.exp() - lv - 1.0).mean()
            mu = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        return self.decoder(mu)[:, 0].float(), kl


def inputs(paths, heldout):
    points = []
    options = []
    meta = []
    cursor = 0
    for path in paths:
        table = np.load(path / "signals.npy")
        c, n, dim = table.shape
        with np.load(path / "samples.npz") as f:
            ev = f["events"]
            ev = ev[ev[:, 4] != heldout]
            attrs = f["meta"][ev[:, 0]]
        ch, a, b, k, _ = ev.T
        middle = (a + b) // 2
        loc = ch * n + cursor
        options.append(np.column_stack([loc + middle, a - middle, b - middle, k, loc, loc + n - 1]))
        meta.append(attrs)
        points.append(torch.as_tensor(table.reshape(-1, dim), dtype=torch.float32, device="cuda"))
        cursor += c * n
    return (
        torch.cat(points, 0),
        torch.tensor(np.concatenate(options), device="cuda"),
        torch.tensor(np.concatenate(meta), device="cuda"),
    )


def sample(source, cfg):
    table, events, meta = source
    n = cfg["batch"]
    w = cfg["length"]
    selection = torch.randint(len(events), (n,), device="cuda")
    mid, a, b, k, lo, hi = events[selection].T
    delta = torch.randint(-180, 181, (n, 1), device="cuda")
    t = torch.arange(w, device="cuda")[None] + delta - w // 2
    where = (t >= a[:, None]) & (t < b[:, None]) & (torch.rand((n, 1), device="cuda") > 0.15)
    idx = (t + mid[:, None]).maximum(lo[:, None]).minimum(hi[:, None])
    current = table[idx]
    forward = (idx + where.long() * k[:, None]).minimum(hi[:, None]).maximum(lo[:, None])
    current[:, :, :2] = table[forward, :2]
    r = torch.rand(n, device="cuda")
    candidate = torch.where(
        r < 0.56,
        -k,
        torch.where(r < 0.71, k, torch.sign(k) * torch.randint(-12, 13, (n,), device="cuda")),
    )
    candidate = torch.where(candidate == 0, 1, candidate)
    targets = (where & (candidate[:, None] == -k[:, None])).float()
    weight = 1.0
    if cfg.get("risk"):
        # Score a proposed alignment by the fraction of the local error it can remove.
        # Near the end of a displaced interval the original sample can be unrecoverable.
        tick = torch.arange(w, device="cuda")[None] + candidate[:, None]
        delta = current[:, :, 0].gather(1, tick.clip(0, w - 1)) - current[:, :, 0]
        truth = table[idx, 0] - current[:, :, 0]
        energy = delta.square()
        projection = (truth * delta / (energy + 1.0e-9)).clip(0.0, 1.0)
        targets = targets * torch.where(energy > 1.0e-7, projection, 1.0)
        # Bound the impact of isolated activity jumps while prioritizing costly errors.
        weight = (0.45 + torch.asinh(4.0 * abs(delta)).clip(0.0, 3.0)).detach()
    return build(current, meta[selection], candidate), targets, weight


def train(paths, cfg, folder, fold):
    seed = cfg["seed"] + fold
    torch.manual_seed(seed)
    source = inputs(paths, fold)
    f, _, _ = sample(source, cfg)
    dim = f.shape[1]
    model = Clock(dim, cfg["width"]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.008, fused=True)
    start = 0
    path = folder / f"fold{fold}.pt"
    if path.exists():
        snap = torch.load(path, map_location="cuda", weights_only=True)
        model.load_state_dict(snap["model"])
        opt.load_state_dict(snap["opt"])
        start = snap["step"]
        torch.cuda.set_rng_state(snap["rng"].cpu())
        del snap
    print(
        time.strftime("%F %T"),
        "samples",
        len(source[1]),
        "dim",
        dim,
        "start",
        start,
        flush=True,
    )
    total = cfg["steps"]
    for i in range(start, total):
        x, y, wt = sample(source, cfg)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred, kl = model(x)
        ee = F.binary_cross_entropy_with_logits(pred, y, reduction="none") * wt
        loss = ee[:, 48:-48].mean() + cfg["kl"] * kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.param_groups[0]["lr"] = cfg["lr"] * (0.2 + 0.8 * math.cos(i * math.pi / (2 * total)) ** 2)
        opt.step()
        if i in (1, 99) or (i + 1) % 300 == 0 or i + 1 == total:
            with torch.no_grad():
                q = torch.sigmoid(pred)
                accuracy = (q * y).sum() / y.sum().clip(min=1)
                print(
                    time.strftime("%F %T"),
                    i + 1,
                    "loss %.4f hit %.3f mean %.3f" % (loss.item(), accuracy.item(), q.mean().item()),
                    "MiB",
                    torch.cuda.max_memory_allocated() // 2**20,
                    flush=True,
                )
        if (i + 1) % 600 == 0 or i + 1 == total:
            save(
                dict(
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    step=i + 1,
                    rng=torch.cuda.get_rng_state(),
                    dim=dim,
                    config=cfg,
                ),
                path,
            )
    return model.eval()


if __name__ == "__main__":
    wd = Path(sys.argv[1])
    settings = json.loads((wd / "config.json").read_text())
    torch.backends.cudnn.allow_tf32 = True
    train(
        [Path(r) for r in settings["inputs"]],
        settings["cfg"],
        Path(settings["folder"]),
        settings["fold"],
    )
