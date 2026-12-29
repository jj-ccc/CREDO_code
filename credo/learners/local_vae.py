"""A short-window conditional VAE with balanced impulse and interval likelihoods.

The latent state has separate outputs for inferred displacement and fault attribution.
Channel identity is learned from the observed panel, not from a benchmark label.
"""

from pathlib import Path
import sys, json, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


from credo.learners import temporal, masked as mv, consensus
from credo.learners.trajectory import make_features
from credo.proposals.repair import Evidence, spread
from credo.manifold.pipeline import run_id_of


class Local(nn.Module):
    def __init__(self, C, w):
        super().__init__()
        self.emb = nn.Embedding(C, 8)
        self.trunk = nn.Sequential(
            nn.Conv1d(30, w, 1),
            *[mv.Block(w, d) for d in (1, 2, 4, 8, 16, 32, 8, 4, 1)],
            nn.Conv1d(w, 48, 1),
        )
        self.head = nn.Sequential(
            nn.Conv1d(24, w, 1), mv.Block(w, 1), mv.Block(w, 2), nn.Conv1d(w, 10, 1)
        )

    def forward(self, x, peer, obs, c, step):
        def smooth(v, k):
            return F.avg_pool1d(v[:, None], k, 1, k // 2, count_include_pad=False)[:, 0]

        def scale(a):
            return torch.asinh(a / step).clamp(-5, 5)

        lo = torch.roll(x, 1, 1)
        hi = torch.roll(x, -1, 1)
        dev = x - lo
        p, m, m2, m3 = peer.unbind(-1)
        x0 = x - smooth(x, 11)
        x1 = x - smooth(x, 43)
        sig = smooth(scale(dev).abs(), 17)
        base = smooth(scale(dev).abs(), 97)
        v = [
            torch.asinh(x),
            scale(dev),
            scale(x - hi),
            scale(x - 0.5 * (lo + hi)),
            scale(x - smooth(x, 5)),
            scale(x0),
            scale(x1),
            scale(x - smooth(x, 97)),
            torch.asinh(p),
            torch.asinh(x - p),
            scale(x - p),
            scale(x0 - m),
            scale(m),
            scale(x1 - m3),
            scale(m2),
            scale(m3),
            step.log().expand_as(x),
            obs,
            sig,
            base,
            sig - base,
            smooth((dev * (x - hi) > 0).float(), 17),
        ]
        a = torch.cat((torch.stack(v, 1), self.emb(c)[:, :, None].expand(-1, -1, x.size(1))), 1)
        mu, lv = self.trunk(a).chunk(2, 1)
        if self.training:
            lv = lv.float().clamp(-10.0, 3.0)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
            kl = 0.5 * (lv.exp() + mu.float().square() - lv - 1.0).mean()
        else:
            z = mu
            kl = 0.0
        out = self.head(z).float()
        return out[:, 0] + out[:, 1] * (0.5 * (lo + hi) - x), out[:, 2:], kl


def train(inputs, base, fold, uid, cfg, k):
    target, peer, visible, step, trust = inputs
    torch.manual_seed(cfg["seed"] + k)
    net = Local(base.shape[1], cfg["width"]).cuda()
    opt = torch.optim.AdamW(net.parameters(), fused=True, weight_decay=0.004)
    dst = Path(cfg["folder"]) / f"fold{k}.pt"
    start = 0
    if dst.exists():
        st = torch.load(dst, map_location="cuda", weights_only=True)
        net.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        torch.cuda.set_rng_state(st["rng"].cpu())
        start = st["step"]
    b, w, n = cfg["batch"], cfg["length"], cfg["steps"]
    if start >= n:
        return net.eval()
    idx, shock, kind = temporal.library(base, fold, uid, cfg, k)
    print(time.strftime("%F %T"), "fold", k, "events", len(idx), flush=True)
    ts = torch.arange(w, device="cuda")
    cls_weight = torch.tensor([1.0, 8.0, 1.0, 0.6, 1.25, 1.25, 1.75, 0.7], device="cuda")
    net.train()
    for i in range(start, n):
        s = torch.randint(0, len(idx), (b,), device="cuda")
        rows = idx[s, 0, None] + ts
        c = idx[s, 1].long()
        raw = target[rows, c[:, None]]
        delta = shock[s]
        kind_now = kind[s].long()
        # A no-op intervention has no anomaly evidence. Preserve it as a negative.
        on = (torch.rand(b, 1, device="cuda") > 0.16) & (delta.abs().amax(1, keepdim=True) > 0.025)
        delta = delta * on
        labels = kind_now * on
        obs = visible[rows, c[:, None]]
        rel = trust[rows, c[:, None]]
        sd = step[c, None]
        opt.param_groups[0]["lr"] = float(
            cfg["lr"] * min(1.0, (i + 1) / 150) * (0.05 + 0.95 * np.cos(0.5 * np.pi * i / n) ** 2)
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred, logits, kl = net(raw + delta, peer[rows, c[:, None]], obs, c, sd)
        err = (pred + delta) / (0.32 + sd)
        cost = 1.8 * torch.sqrt(err.square() + 1.8**2) - 1.8**2
        post = F.cross_entropy(logits, labels, reduction="none")
        loss = (rel * cls_weight[labels] * (cost + 0.21 * post)).mean() + cfg["beta"] * kl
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
    _, peer, visible, step, _ = inputs
    T, C = z.shape
    starts = np.unique(np.r_[np.arange(0, T - w + 1, w // 4), T - w])
    starts = starts[np.any(fold[starts[:, None] + np.arange(w)] == k, axis=1)]
    t = np.repeat(starts, C)
    ch = np.tile(np.arange(C), len(starts))
    tri = np.maximum(0.02, np.sin(np.linspace(0, np.pi, w)) ** 2)[:, None]
    out = np.zeros((T, C, 9), np.float32)
    norm = np.zeros((T, C, 1), np.float32)
    for i in range(0, len(t), 192):
        rows = torch.as_tensor(t[i : i + 192, None] + np.arange(w), device=z.device)
        c = torch.as_tensor(ch[i : i + 192], device=z.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred, logits, _ = net(
                z[rows, c[:, None]],
                peer[rows, c[:, None]],
                visible[rows, c[:, None]],
                c,
                step[c, None],
            )
        result = torch.cat((pred[:, None], logits.softmax(1)), 1).transpose(1, 2).cpu().numpy()
        for a, b, l in zip(t[i : i + 192], ch[i : i + 192], result):
            out[a : a + w, b] += l * tri
            norm[a : a + w, b] += tri
    return out[fold == k] / norm[fold == k]


def run(wd):
    cfg = json.loads((wd / "config.json").read_text())
    art = Path(cfg["art"])
    dst = Path(cfg["folder"])
    x = np.load(wd / "dirty.npy")
    ev = Evidence(x, art)
    y = np.load(next(art.glob("repaired_centred_*.npy")))
    obs = np.isfinite(x)
    base = ((y - ev.m) / ev.s).clip(-14, 14)
    z = np.where(obs, ((x - ev.m) / ev.s).clip(-14, 14), base)
    ts, vlm = consensus.judges(ev)
    pi = np.load(art / "state_r2s.npz")["pi1"]
    trust = (
        np.nan_to_num(pi, nan=0.35).clip(0.12, 1.0)
        * np.where((ts < 0.30) | (vlm > 0), 0.55, 1.0)
        * np.where(obs, 1.0, 0.15)
    )
    spread0 = np.maximum(
        spread(np.diff(z, axis=0)), np.quantile(abs(np.diff(z, axis=0)), 0.74, axis=0)
    ).clip(0.025, 2.0)
    inputs = [
        torch.as_tensor(a, dtype=torch.float32, device="cuda")
        for a in (base, make_features(z), obs, spread0, trust)
    ]
    zz = torch.as_tensor(z, device="cuda", dtype=torch.float32)
    fold = np.arange(len(z)) // min(cfg["segment"], len(z) // 5) % 2
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    buff = np.zeros((*x.shape, 9), np.float32)
    for k in (0, 1):
        net = train(inputs, base, fold, run_id_of(x), cfg, k)
        buff[fold == k] = infer(net, zz, inputs, cfg["length"], k, fold)
    tmp = dst / "working.npz"
    np.savez(tmp, delta=buff[:, :, 0], prob=buff[:, :, 1:].astype(np.float16))
    tmp.replace(dst / "pred.npz")
    print("saved", dst, "peak", torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
