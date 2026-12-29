"""Masked conditional VAE for synchronous gaps, given irregularly spaced visible rows."""

import json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


from credo.learners.masked import save
from credo.learners import activity
from credo.manifold.pipeline import run_id_of
from credo.manifold.part_c2 import selfcheck_common as sc
from credo.continuity import continuity


def prepare(x, y, cfg):
    profile = continuity.profile(x, y)
    regime = continuity.motion(profile[2])
    w = profile[0]
    if regime in ("steps", "idle"):
        mask = continuity.detect(profile, 0.035, 0.5 if regime == "idle" else 0.3, 0.6)
    else:
        mask = w
    t, pair, scale, mag, k, strength = activity.state(x, mask)
    weights = activity.exposure(pair, mag, k, 8, 0.05) if strength > 0.055 else np.ones(len(t))
    exposure = np.cumsum(np.maximum(weights / np.mean(weights), 0.04))
    good = t[~mask]
    delta = abs(np.diff(x, axis=0)[pair[1:]])
    broad = np.std(x[good], axis=0)
    speed = np.maximum(
        np.percentile(delta, 90, axis=0),
        np.minimum(0.07 * broad, np.std(delta, axis=0)),
    )
    speed = np.maximum(speed, np.maximum(1.0e-7, 0.001 * broad))
    mid = np.median(x[good], axis=0)
    features = np.column_stack([np.arcsinh((x[good] - mid) / speed), x[good]])
    return dict(
        mask=mask,
        t=good,
        features=features,
        speed=speed,
        exposure=exposure,
        state=regime,
    )


def generate(x, data, fold, k, cfg, rid):
    n = len(x)
    allowed = (fold != k) & ~data["mask"]
    # Sample the same common-seeder hole for all channels.
    plan = sc.plan(
        x[:, :1],
        allowed[:, None],
        "hole",
        rid + "|row|" + str(cfg["seed"] + k),
        n_per=min(38000, n * 2),
    )
    pad = 4 * cfg["context"]
    draws = []
    for h in plan:
        a, b = h.s, h.e
        if b - a > cfg["maxgap"] or a < pad or b + pad >= n:
            continue
        if fold[a - pad] == k or fold[b + pad] == k:
            continue
        for t in range(a, b):
            draws.append((a, b, t))
    return np.unique(draws, axis=0)


def locs(good, spans, radius):
    left = np.searchsorted(good, spans[:, 0]) - 1
    right = np.searchsorted(good, spans[:, 1])
    earlier = left[:, None] - np.arange(radius)
    later = right[:, None] + np.arange(radius)
    return np.column_stack([spans[:, 2], earlier, later]).astype("i8")


def inference(good, mask, radius):
    t = np.arange(len(mask))
    l = np.maximum.accumulate(np.where(mask, -1, t)) + 1
    h = np.minimum.accumulate(np.where(mask, len(mask), t)[::-1])[::-1]
    rows = np.column_stack([l, h, t])[mask]
    return locs(good, rows, radius)


def tensors(x, d):
    to = lambda v: torch.as_tensor(v, device="cuda")
    return (
        to(d["features"].astype("f")),
        to(d["t"]),
        to(d["speed"].astype("f")),
        to(d["exposure"].astype("f")),
        to(x.astype("f")),
    )


def build(data, draw, flip=False):
    fields, observed, speed, exposure, allx = data
    n, r = draw.shape[0], (draw.shape[1] - 1) // 2
    time = draw[:, 0]
    order = draw[:, 1:].view(n, 2, r).clamp(0, len(fields) - 1)
    if flip:
        order = order.flip(1)
    positions = observed[order]
    gap = abs(time[:, None, None] - positions)
    phase = abs(exposure[time][:, None, None] - exposure[positions])
    level, x = fields[order].chunk(2, -1)
    boundary = x[:, :, 0]
    center = 0.5 * (boundary[:, 0] + boundary[:, 1])
    anchor = (boundary - center[:, None]) / speed
    u = (x - boundary[:, :, None]) / speed
    duration = abs(positions[:, :, 1:] - positions[:, :, :-1]).clip(min=1)
    velocity = (u[:, :, 1:] - u[:, :, :-1]) / duration[:, :, :, None]
    a = gap[:, :, 0].float()
    q = a[:, 0] / a.sum(1).clamp_min(1)
    b = phase[:, :, 0]
    z = b[:, 0] / b.sum(1).clamp_min(1.0e-5)
    lo, hi = anchor.unbind(1)
    travel = hi - lo
    linear = lo + q[:, None] * travel
    nearby = lo + z[:, None] * travel
    edge = anchor - velocity[:, :, 0] * a[:, :, None]
    margin = torch.maximum(0.4 * abs(travel), torch.ones_like(travel) * 0.5)
    edge = edge.maximum(torch.minimum(lo, hi)[:, None] - margin[:, None]).minimum(
        torch.maximum(lo, hi)[:, None] + margin[:, None]
    )
    choices = torch.stack([lo, hi, linear, nearby, edge[:, 0], edge[:, 1]], 2)

    def local(v):
        return v.flatten(1, 2).transpose(1, 2)

    def shared(v):
        return v.reshape(n, 1, -1).expand(-1, x.shape[-1], -1)

    f = [
        torch.asinh(choices),
        torch.asinh(abs(choices)),
        local(torch.asinh(u[:, :, 1:])),
        local(torch.asinh(velocity)),
        local(level[:, :, :1]),
        shared(gap.float().log1p()),
        shared(phase.log1p()),
        shared(q),
        shared(z),
        shared(torch.asinh(velocity).mean(3)),
        shared(torch.asinh(abs(velocity)).mean(3)),
    ]
    return (
        torch.cat(f, 2).clip(-6.0, 6.0),
        choices,
        (allx[time] - center) / speed,
        center,
    )


class Bridge(nn.Module):
    def __init__(self, features, dim, cfg):
        super().__init__()
        width = cfg["width"]
        self.coupled = cfg["coupled"]
        self.tokens = nn.Parameter(torch.randn(1, dim, 8) * 0.05)

        def layer(m):
            return nn.Sequential(nn.Linear(m, width), nn.LayerNorm(width), nn.SiLU())

        self.history = nn.Sequential(layer(features + 8), layer(width))
        if self.coupled:
            self.peers = nn.Linear(dim, dim, bias=False)
        self.encoder = nn.Sequential(layer(width * (2 if self.coupled else 1)), nn.Linear(width, 32))
        self.decoder = nn.Sequential(layer(16), layer(width), nn.Linear(width, 8))

    def forward(self, v, bank):
        inp = self.history(torch.cat([v, self.tokens.expand(len(v), -1, -1)], 2))
        if self.coupled:
            other = self.peers(inp.transpose(1, 2)).transpose(1, 2)
            inp = torch.cat([inp, other], 2)
        mean, logvar = self.encoder(inp).chunk(2, -1)
        kl = 0.0
        if self.training:
            mean = mean.float()
            lv = logvar.float().clip(-9.0, 3.0)
            kl = 0.5 * (mean.square() + lv.exp() - lv - 1.0).mean()
            mean = mean + torch.randn_like(mean) * torch.exp(0.5 * lv)
        q = self.decoder(mean).float()
        weights = torch.softmax(q[:, :, :6], 2)
        mu = (weights * bank).sum(2) + 0.4 * torch.tanh(q[:, :, 6])
        return mu, q[:, :, 7].clip(-4.0, 2.0), kl


def train(cfg, d, x, fold, k, data, dst, rid):
    torch.manual_seed(cfg["seed"] + k)
    points = generate(x, d, fold, k, cfg, rid)
    samples = torch.as_tensor(locs(d["t"], points, cfg["context"]), device="cuda")
    features = build(data, samples[:3])[0].shape[-1]
    net = Bridge(features, x.shape[-1], cfg).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, fused=True, weight_decay=0.012)
    ckpt = dst / f"fold{k}.pt"
    start = 0
    if ckpt.is_file():
        ck = torch.load(ckpt, map_location="cuda", weights_only=True)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
        torch.cuda.set_rng_state(ck["rng"].cpu())
    print(
        time.strftime("%F %T"),
        k,
        "examples",
        len(samples),
        "features",
        features,
        flush=True,
    )
    for j in range(start, cfg["steps"]):
        batch = samples[torch.randint(len(samples), (cfg["batch"],), device="cuda")]
        f, choices, target, _ = build(data, batch, j % 2 == 1)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y, ln, kl = net(f, choices)
        err = y - target
        # Learn a local scale as an auxiliary signal, with a heavy-tailed likelihood.
        huber = F.smooth_l1_loss(y, target, beta=cfg["beta"])
        nll = ln + 1.5 * torch.log1p(0.5 * err.square() * torch.exp(-2 * ln))
        loss = huber + cfg["aux"] * nll.mean() + cfg["kl"] * kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.param_groups[0]["lr"] = (
            cfg["lr"]
            * min(1.0, (j + 1) / 150)
            * (0.10 + 0.90 * np.cos(j * np.pi / (2 * cfg["steps"])) ** 2)
        )
        opt.step()
        if (j + 1) % 400 == 0 or j + 1 == cfg["steps"]:
            print(
                time.strftime("%F %T"),
                k,
                "step",
                j + 1,
                "huber",
                round(huber.item(), 6),
                flush=True,
            )
            save(
                dict(
                    net=net.state_dict(),
                    opt=opt.state_dict(),
                    step=j + 1,
                    rng=torch.cuda.get_rng_state(),
                ),
                ckpt,
            )
    return net.eval()


@torch.no_grad()
def evaluate(net, data, points):
    out = []
    for i in range(0, len(points), 512):
        draw = torch.as_tensor(points[i : i + 512], device="cuda")
        pred = []
        for rev in [False, True]:
            features, bank, _, center = build(data, draw, rev)
            z, ln, _ = net(features, bank)
            pred.append(torch.stack([z * data[2] + center, torch.exp(ln) * data[2]], -1))
        out.append(((pred[0] + pred[1]) * 0.5).cpu().numpy())
    return np.concatenate(out)


def main(wd):
    cfg = json.loads((wd / "config.json").read_text())
    dst = Path(cfg["folder"])
    x = np.load(wd / "dirty.npy")
    y = np.load(cfg["parent"])
    d = prepare(x, y, cfg)
    data = tensors(x, d)
    fold = np.arange(len(x)) // cfg["segment"] % 2
    test = inference(d["t"], d["mask"], cfg["context"])
    result = np.empty((len(test), x.shape[1], 2), dtype="f")
    for k in [0, 1]:
        model = train(cfg, d, x, fold, k, data, dst, run_id_of(x))
        valid = fold[test[:, 0]] == k
        result[valid] = evaluate(model, data, test[valid])
    np.savez(dst / "temp.npz", t=test[:, 0], pred=result[:, :, 0], sd=result[:, :, 1])
    (dst / "temp.npz").replace(dst / "pred.npz")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
