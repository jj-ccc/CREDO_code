"""Estimate conditional measurement noise and its inverse with the hole-free self-checks.

Each training example inherits the native seeder's signed scale and random stream.
The decoder infers both a local noise probability and a clean conditional mean.
"""

from pathlib import Path
import sys, time, json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter1d, uniform_filter1d


from credo.manifold.part_c2 import selfcheck_common as sc
from credo.manifold.pipeline import run_id_of
from credo.proposals.repair import Evidence, spread, med
from credo.learners import consensus, jitter, masked as mv
from credo.learners.trajectory import make_features


class ErrorVAE(nn.Module):
    def __init__(self, c, w):
        super().__init__()
        self.identity = nn.Embedding(c, 8)
        self.enc = nn.Sequential(
            nn.Conv1d(30, w, 1),
            *[mv.Block(w, d) for d in [1, 2, 4, 8, 16, 32, 1, 2]],
            nn.Conv1d(w, 40, 1),
        )
        self.dec = nn.Sequential(nn.Conv1d(20, w, 1), mv.Block(w, 1), mv.Block(w, 4), nn.Conv1d(w, 7, 1))

    def forward(self, x, peer, c, scale):
        def mean(y, k):
            return F.avg_pool1d(y[:, None], k, 1, k // 2, count_include_pad=False)[:, 0]

        def standard(y):
            return torch.asinh(y / scale).clamp(-5, 5)

        a = x - torch.roll(x, 1, 1)
        b = x - torch.roll(x, -1, 1)
        v = standard(a)
        flips = (a * b > 0).float()
        p, h1, h2, h3 = peer.unbind(2)
        e = x - mean(x, 11)
        inputs = [
            torch.asinh(x),
            v,
            standard(b),
            standard(a + b),
            standard(x - mean(x, 5)),
            standard(e),
            standard(x - mean(x, 41)),
            standard(e - h1),
            standard(p - x),
            standard(h1),
            standard(h3),
            torch.log(scale).expand_as(x),
            flips,
        ]
        for k in [7, 23, 75]:
            inputs.extend([mean(flips, k), mean(v.abs(), k), mean(v.square(), k)])
        parts = torch.cat(
            [
                torch.stack(inputs, 1),
                self.identity(c)[:, :, None].expand(-1, -1, x.size(1)),
            ],
            1,
        )
        mu, lv = self.enc(parts).chunk(2, 1)
        if self.training:
            lv = lv.float().clamp(-10, 3)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
            kl = 0.5 * (lv.exp() - 1.0 - lv + mu.float().square()).mean()
        else:
            z = mu
            kl = 0.0
        o = self.dec(z).float()
        experts = torch.stack([x, mean(x, 3), mean(x, 7), mean(x, 15), mean(x, 27)], 1)
        correction = ((experts - x[:, None]) * o[:, :5].softmax(1)).sum(1) + o[:, 5] * scale
        return correction, o[:, 6], kl


def examples(base, cfg, fold, k, uid):
    n, c = base.shape
    w = cfg["length"]
    mask = np.broadcast_to((fold != k)[:, None], base.shape)
    key = uid + "|variation|" + str(cfg["seed"]) + "|" + str(k)
    events = sc.plan(base, mask, "noise", key, n_per=cfg["per"])
    rng = np.random.default_rng(cfg["seed"] + k)
    begin = np.maximum.accumulate(np.where(np.r_[True, np.diff(fold) != 0], np.arange(n), 0))
    end = np.minimum.accumulate(np.where(np.r_[np.diff(fold) != 0, True], np.arange(n) + 1, n)[::-1])[
        ::-1
    ]
    args = []
    effect = []
    support = []
    for f in events:
        if end[f.s] - begin[f.s] < w:
            continue
        t = int(
            np.clip(
                rng.integers(f.s, f.e) - rng.integers(w // 4, 3 * w // 4),
                begin[f.s],
                end[f.s] - w,
            )
        )
        a = max(t, f.s)
        b = min(t + w, f.e)
        synthetic = sc.Fault("noise", 0, 0, f.e - f.s, amp=f.amp, seed=f.seed)
        y, _ = sc.apply(base[f.s : f.e, f.c, None], [synthetic], rel=key + "|" + str(f.c))
        delta = np.zeros(w, np.float32)
        delta[a - t : b - t] = y[a - f.s : b - f.s, 0] - base[a:b, f.c]
        obs = np.zeros(w, np.float32)
        obs[a - t : b - t] = float(abs(f.amp) > 1.0e-7)
        args.append([t, f.c])
        effect.append(delta)
        support.append(obs)
    return [torch.as_tensor(np.asarray(v), device="cuda") for v in (args, effect, support)]


def train(inputs, base, cfg, k, fold, uid):
    torch.manual_seed(cfg["seed"] + k)
    net = ErrorVAE(base.shape[1], cfg["width"]).cuda()
    opt = torch.optim.AdamW(net.parameters(), fused=True, weight_decay=0.003)
    dst = Path(cfg["folder"]) / f"fold{k}.pt"
    n, b, w = cfg["steps"], cfg["batch"], cfg["length"]
    start = 0
    if dst.exists():
        st = torch.load(dst, map_location="cuda", weights_only=True)
        net.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        torch.cuda.set_rng_state(st["rng"].cpu())
        start = st["step"]
    if start >= n:
        return net.eval()
    ix, noise, mask = examples(base, cfg, fold, k, uid)
    print(time.strftime("%F %T"), "fold", k, "examples", len(ix), flush=True)
    t = torch.arange(w, device="cuda")
    x, peer, step, trust = inputs
    for i in range(start, n):
        j = torch.randint(len(ix), (b,), device="cuda")
        r = ix[j, 0, None] + t
        c = ix[j, 1]
        clean = x[r, c[:, None]]
        hit = torch.rand(b, 1, device="cuda") > 0.21
        delta = noise[j] * hit
        active = mask[j] * hit
        reliability = trust[r, c[:, None]]
        s = step[c, None]
        opt.param_groups[0]["lr"] = float(
            cfg["lr"] * min(1.0, (i + 1) / 180) * (0.06 + 0.94 * np.cos(0.5 * np.pi * i / n) ** 2)
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            y, logit, kl = net(clean + delta, peer[r, c[:, None]], c, s)
        residual = (y + delta) / s
        score = F.binary_cross_entropy_with_logits(logit, active, reduction="none")
        cost = 2.5 * torch.sqrt(6.25 + residual.square()) - 6.25
        loss = ((cost + 0.28 * score) * reliability).mean() + cfg["beta"] * kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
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
            mv.save(
                dict(
                    step=i + 1,
                    model=net.state_dict(),
                    optimizer=opt.state_dict(),
                    rng=torch.cuda.get_rng_state(),
                ),
                dst,
            )
    return net.eval()


@torch.inference_mode()
def infer(net, z, inputs, w, k, fold):
    x, peer, step, _ = inputs
    T, C = x.shape
    starts = np.unique(np.r_[np.arange(0, T - w + 1, w // 4), T - w])
    starts = starts[np.any(fold[starts[:, None] + np.arange(w)] == k, axis=1)]
    t = np.repeat(starts, C)
    ch = np.tile(np.arange(C), len(starts))
    tri = np.maximum(0.02, np.sin(np.linspace(0, np.pi, w)) ** 2)[:, None]
    out = np.zeros((T, C, 2), np.float32)
    norm = np.zeros((T, C, 1), np.float32)
    for i in range(0, len(t), 192):
        rows = torch.as_tensor(t[i : i + 192, None] + np.arange(w), device=z.device)
        c = torch.as_tensor(ch[i : i + 192], device=z.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            d, logit, _ = net(z[rows, c[:, None]], peer[rows, c[:, None]], c, step[c, None])
        arr = torch.stack((d, logit.sigmoid()), -1).cpu().numpy()
        for a, b, l in zip(t[i : i + 192], ch[i : i + 192], arr):
            out[a : a + w, b] += l * tri
            norm[a : a + w, b] += tri
    return out[fold == k] / norm[fold == k]


def run(wd):
    cfg = json.loads((wd / "config.json").read_text())
    art = Path(cfg["art"])
    dst = Path(cfg["folder"])
    x = np.load(wd / "dirty.npy")
    ev = Evidence(x, art)
    ts, vlm = consensus.judges(ev)
    pi = np.load(art / "state_r2s.npz")["pi1"]
    y = np.load(next(art.glob("repaired_centred_*.npy")))
    z = ((np.where(np.isfinite(x), x, y) - ev.m) / ev.s).clip(-18, 18)
    base = ((y - ev.m) / ev.s).clip(-18, 18)
    _, score, flips, closed, present, _, sd = jitter.features(ev, 19)
    suspects = (score > 1.55) & (flips > 0.5) & (present > 0.72) & closed
    trust = (
        np.nan_to_num(pi, nan=0.35).clip(0.25, 1.0)
        * np.where((ts < 0.30) | (vlm > 0), 0.55, 1.0)
        * np.where(np.isfinite(x), 1.0, 0.1)
    )
    trust *= np.where(suspects, 0.32, 1.0)
    if cfg["pilot"]:
        lp = gaussian_filter1d(base, 1.25, axis=0)
        guided = (ev.gl - ev.m) / ev.s
        smooth = 0.75 * lp + 0.25 * guided.clip(-18, 18)
        base = np.where(suspects, 0.12 * base + 0.88 * smooth, base)
    motion = np.nanquantile(abs(np.diff(z, axis=0)), 0.74, axis=0)
    steps = motion.clip(0.015, 2.0)
    inputs = [
        torch.as_tensor(v, dtype=torch.float32, device="cuda")
        for v in (base, make_features(z), steps, trust)
    ]
    zz = torch.as_tensor(z, dtype=torch.float32, device="cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    fold = np.arange(len(z)) // min(cfg["segment"], len(z) // 5) % 2
    output = np.empty((*x.shape, 2), np.float32)
    for k in (0, 1):
        net = train(inputs, base, cfg, k, fold, run_id_of(x))
        output[fold == k] = infer(net, zz, inputs, cfg["length"], k, fold)
    tmp = dst / "working.npz"
    np.savez(tmp, delta=output[:, :, 0], prob=output[:, :, 1])
    tmp.replace(dst / "pred.npz")
    print("saved", dst, "peak", torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
