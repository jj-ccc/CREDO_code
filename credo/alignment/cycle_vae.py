"""Variational reconstruction on the ordinary time axis and on the estimated activity cycle."""

from pathlib import Path
import json, sys, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


from credo.learners.masked import Block, save
from credo.proposals.repair import spread
from credo.manifold.pipeline import run_id_of
from credo.manifold.part_c2 import selfcheck_common as sc
from credo.alignment.cycle import channels, periods


class Cyclic(nn.Module):
    def __init__(self, dim, p, cfg):
        super().__init__()
        self.p = p
        width = cfg["width"]
        self.peers = cfg["peers"]
        self.embed = nn.Embedding(dim, 8)
        layers = [1, 2, 4, p, 1, 2 * p, 4 * p, 8, 1, p]
        self.encoder = nn.Sequential(
            nn.Conv1d(40 + (2 * dim if self.peers else 0), width, 1),
            *[Block(width, k) for k in layers],
            nn.Conv1d(width, 48, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(24, width, 1),
            Block(width, 1),
            Block(width, p),
            Block(width, 3),
            nn.Conv1d(width, 10, 1),
        )

    def forward(self, values, ok, c):
        # Attend to the same phase before and after the gap, with explicit masks.
        n, w, d = values.shape
        idx = c[:, None, None].expand(-1, w, 1)
        x = values.gather(2, idx)[:, :, 0]
        good = ok.gather(2, idx)[:, :, 0]
        tick = torch.arange(w, device=values.device)[None, :]
        lo = torch.cummax(torch.where(good, tick, -1), 1).values
        hi = torch.cummin(torch.where(good, tick, w).flip(1), 1).values.flip(1)
        lo = torch.where(lo < 0, hi, lo).clip(0, w - 1)
        hi = torch.where(hi >= w, lo, hi)
        dl = (tick - lo).float().clamp_min(0)
        dr = (hi - tick).float().clamp_min(0)
        ratio = dl / (dl + dr).clamp_min(1.0)
        visible = torch.where(good, x, 0.0)
        l = visible.gather(1, lo)
        r = visible.gather(1, hi)
        prior = l + (r - l) * ratio
        features = [
            good.float(),
            l,
            r,
            prior,
            dl.log1p(),
            dr.log1p(),
            ratio,
            abs(l - r),
        ]
        anchors = [prior, l, r]
        for direction in (-1, 1):
            for lag in (self.p, 2 * self.p, 3 * self.p, 5 * self.p):
                t = tick + lag * direction
                has = (t >= 0) & (t < w)
                u = t.clip(0, w - 1)[0]
                seen = good[:, u] & has
                signal = visible[:, u]
                features.extend([seen.float(), (signal - prior) * seen])
                if lag == self.p:
                    anchors.append(torch.where(seen, signal, prior))

        def local(z, k):
            return F.avg_pool1d(z[:, None], k, 1, k // 2, count_include_pad=False)[:, 0]

        for k in (9, 25, 75, 149):
            mass = local(good.float(), k)
            u = local(visible, k) / mass.clip(min=0.001)
            features.extend([mass, u - prior])
            if k in (25, 149):
                anchors.append(torch.where(mass > 0.02, u, prior))
        f = [
            torch.asinh(torch.stack(features, 1)),
            self.embed(c)[:, :, None].expand(-1, -1, w),
        ]
        if self.peers:
            other = ok & (torch.arange(d, device=ok.device)[None, None, :] != c[:, None, None])
            v = torch.where(other, torch.asinh(values), 0.0)
            f.extend([v.transpose(1, 2), other.transpose(1, 2).float()])
        mu, lv = self.encoder(torch.cat(f, dim=1)).chunk(2, 1)
        kl = 0.0
        if self.training:
            lv = lv.float().clip(-10.0, 2.0)
            kl = 0.5 * (lv.exp() + mu.float().square() - 1.0 - lv).mean()
            mu = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        output = self.decoder(mu).float()
        votes = torch.softmax(output[:, 1:8], 1)
        z = (torch.stack(anchors, 1) * votes).sum(1) + output[:, 0]
        return z, output[:, 8], output[:, 9], kl


def fit(data, cfg, cols, p, fold, k, raw, rid):
    seed = cfg["seed"] + k
    torch.manual_seed(seed)
    width = cfg["length"]
    count = cfg["batch"]
    total = cfg["steps"]
    model = Cyclic(raw.shape[1], p, cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.005, fused=True)
    path = Path(cfg["folder"]) / f"fold{k}.pt"
    begin = 0
    if path.is_file():
        old = torch.load(path, map_location="cuda", weights_only=True)
        model.load_state_dict(old["model"])
        opt.load_state_dict(old["optimizer"])
        torch.cuda.set_rng_state(old["rng"].cpu())
        begin = old["step"]
    if begin >= total:
        return model.eval()
    n = len(raw)
    training = np.broadcast_to((fold != k)[:, None], raw.shape)
    intervals = sc.plan(raw, training, "hole", rid + "|cycle|" + str(seed), channels=cols, n_per=9600)
    t = np.arange(n)
    left = np.maximum.accumulate(np.where(np.r_[True, np.diff(fold) != 0], t, 0))
    right = np.minimum.accumulate(np.where(np.r_[np.diff(fold) != 0, True], t + 1, n)[::-1])[::-1]
    draws = []
    for h in intervals:
        if right[h.s] - left[h.s] < width:
            continue
        a = max(left[h.s], h.e - width + 1)
        b = min(right[h.s] - width, h.s)
        if b >= a:
            draws.append((a, b, h.s, h.e, h.c))
    print(time.strftime("%F %T"), "fold", k, "holes", len(draws), flush=True)
    samples = torch.as_tensor(draws, device="cuda")
    values, observed = data
    tick = torch.arange(width, device="cuda")[None, :]
    for i in range(begin, total):
        a, b, l, r, c = samples[torch.randint(len(samples), (count,), device="cuda")].T
        start = a + ((b - a + 1) * torch.rand(count, device="cuda")).long()
        t = start[:, None] + tick
        reverse = torch.rand(count, 1, device="cuda") < 0.5
        t = torch.where(reverse, t.flip(1), t)
        inside = (t >= l[:, None]) & (t < r[:, None])
        target = values[t, c[:, None]]
        valid = observed[t, c[:, None]] & inside
        ok = observed[t]
        ok.scatter_(
            2,
            c[:, None, None].expand(-1, width, 1),
            (observed[t, c[:, None]] & ~inside)[:, :, None],
        )
        opt.param_groups[0]["lr"] = float(
            0.00115 * min(1.0, (i + 1) / 200) * (0.065 + 0.935 * np.cos(0.5 * np.pi * i / total) ** 2)
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred, low, peak, kl = model(values[t], ok, c)
        residual = F.smooth_l1_loss(pred, target, reduction="none", beta=cfg["beta"])
        lowloss = F.binary_cross_entropy_with_logits(low, (target < -0.53).float(), reduction="none")
        highloss = F.binary_cross_entropy_with_logits(peak, (target > 2.4).float(), reduction="none")
        term = residual + cfg["aux"] * (lowloss + highloss)
        loss = ((term * valid).sum(1) / valid.sum(1).clip(min=1)).mean() + 0.001 * kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (i + 1) % 400 == 0 or i + 1 == total:
            print(
                time.strftime("%F %T"),
                "fold",
                k,
                "step",
                i + 1,
                "loss",
                round(float(loss.detach()), 6),
                flush=True,
            )
            save(
                dict(
                    step=i + 1,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    rng=torch.cuda.get_rng_state(),
                ),
                path,
            )
    return model.eval()


@torch.inference_mode()
def infer(model, data, cols, cfg):
    values, obs = data
    n, dim = values.shape
    w = cfg["length"]
    starts = np.unique(np.r_[np.arange(0, n - w + 1, w // 8), n - w])
    locations = np.repeat(starts, len(cols))
    features = np.tile(cols, len(starts))
    weight = np.maximum(0.001, np.sin(np.linspace(0, np.pi, w)) ** 2)
    pred = np.zeros((n, dim))
    mass = np.zeros_like(pred)
    for i in range(0, len(locations), 96):
        pos = locations[i : i + 96]
        ch = features[i : i + 96]
        t = torch.as_tensor(pos[:, None] + np.arange(w), device="cuda")
        c = torch.as_tensor(ch, device="cuda")
        signals = values[t]
        avail = obs[t]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            z = model(signals, avail, c)[0]
            z = 0.5 * (z + model(signals.flip(1), avail.flip(1), c)[0].flip(1))
        for a, b, u in zip(pos, ch, z.cpu().numpy()):
            pred[a : a + w, b] += u * weight
            mass[a : a + w, b] += weight
    return pred / np.maximum(mass, 0.001)


def run(wd):
    cfg = json.loads((wd / "config.json").read_text())
    dst = Path(cfg["folder"])
    x = np.load(wd / "dirty.npy")
    base = np.load(cfg["base"])
    cols = channels(x)
    s, m = spread(x), np.nanmedian(x, axis=0)
    raw = ((base - m) / s).clip(-cfg["cap"], cfg["cap"])
    out = np.zeros((len(x), len(cols)), dtype="f")
    if len(cols):
        p, strength = periods(((x - m) / s)[:, cols])
        p = p if strength > 0.03 and cfg.get("seasonal", True) else 5
        print(
            time.strftime("%F %T"),
            "channels",
            cols,
            "period",
            p,
            "ac",
            strength,
            flush=True,
        )
        data = (
            torch.as_tensor(raw, device="cuda", dtype=torch.float32),
            torch.as_tensor(np.isfinite(x), device="cuda"),
        )
        torch.backends.cudnn.allow_tf32 = True
        fold = np.arange(len(x)) // cfg["segment"] % 2
        for k in (0, 1):
            net = fit(data, cfg, cols, p, fold, k, raw, run_id_of(x))
            pred = infer(net, data, cols, cfg)
            out[fold == k] = pred[fold == k][:, cols] * s[cols] + m[cols]
    np.savez(dst / "working.npz", channels=cols, mean=out)
    (dst / "working.npz").replace(dst / "pred.npz")
    print("saved", dst, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
