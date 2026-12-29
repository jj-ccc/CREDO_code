"""Conditional variational smoother shared between channels.

Combine inward extrapolation from both flanks with independent sensor estimates
at three horizons. Learning is on the original hole self-check and split by time.
"""

import json, time, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import uniform_filter1d


from credo.manifold.part_c2 import selfcheck_common as sc
from credo.manifold.pipeline import run_id_of
from credo.proposals.repair import Evidence, spread
from credo.learners import masked as mv, consensus
from credo.learners.spectrum import linear


def project(y):
    a = y / np.maximum(0.04, y.std(0))
    a = np.clip(a, -4.0, 4.0)
    cov = a.T @ a / len(y)
    prec = np.linalg.inv(cov + 0.035 * np.eye(y.shape[-1]))
    beta = -prec / np.diag(prec)
    np.fill_diagonal(beta, 0.0)
    return y @ ((beta / np.maximum(0.04, y.std(0))[:, None]) * np.maximum(0.04, y.std(0))[None, :])


def make_features(x):
    z = linear(x).clip(-10, 10)
    short = uniform_filter1d(z, 11, axis=0)
    long = uniform_filter1d(z, 81, axis=0)
    med = uniform_filter1d(z, 41, axis=0)
    return np.stack([project(z), project(z - short), project(short - long), project(z - med)], -1)


class Smoother(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.id = nn.Embedding(dim, 8)
        self.enc = nn.Sequential(
            nn.Conv1d(31, hidden, 1),
            *[mv.Block(hidden, d) for d in (1, 2, 4, 8, 16, 32, 1, 4)],
            nn.Conv1d(hidden, 48, 1),
        )
        self.dec = nn.Sequential(
            nn.Conv1d(24, hidden, 1),
            mv.Block(hidden, 1),
            mv.Block(hidden, 4),
            nn.Conv1d(hidden, 7, 1),
        )

    def forward(self, x, ok, peer, step, c):
        n, w = x.shape
        u = torch.arange(w, device=x.device)
        a = torch.cummax(torch.where(ok, u, -1), 1).values
        b = torch.cummin(torch.where(ok, u, w).flip(1), 1).values.flip(1)
        lo = a.clamp_min(0)
        hi = b.clamp_max(w - 1)
        v = x.gather(1, lo)
        t = x.gather(1, hi)
        v = torch.where(a < 0, t, v)
        t = torch.where(b >= w, v, t)
        v = torch.where((a < 0) & (b >= w), 0.0, v)
        t = torch.where((a < 0) & (b >= w), 0.0, t)
        l = (u - a).float()
        r = (b - u).float()
        q = l / (l + r).clamp_min(1.0)
        bridge = v + (t - v) * q

        def avg(z, k):
            return F.avg_pool1d(z[:, None], k, 1, k // 2, count_include_pad=False)[:, 0]

        def smooth(k):
            m = avg(ok.float(), k)
            y = avg(x * ok, k) / m.clamp_min(0.0001)
            return torch.where(m > 0.01, y, bridge)

        short = smooth(9)
        mid = smooth(31)
        wide = smooth(113)
        proxy = peer[:, :, 0]
        refl = proxy.gather(1, lo)
        refr = proxy.gather(1, hi)
        dev = proxy - (1 - q) * refl - q * refr
        p0, p1, p2, p3 = peer.unbind(-1)

        def normalize(v):
            return torch.asinh(v / step).clamp(-5.0, 5.0)

        terms = [
            ok.float(),
            step.log().expand_as(x),
            torch.log1p(l),
            torch.log1p(r),
            q,
            torch.asinh(v),
            torch.asinh(t),
            torch.asinh(bridge),
            torch.asinh(wide),
            normalize(t - v),
            normalize(short - bridge),
            normalize(mid - bridge),
            normalize(wide - bridge),
            normalize(dev),
            normalize(p0 - bridge),
            normalize(p1),
            normalize(p2),
            normalize(p3),
            normalize(bridge - avg(bridge, 5)),
            normalize(bridge - avg(bridge, 17)),
            normalize(bridge - avg(bridge, 49)),
            normalize(p0 - avg(p0, 17)),
            normalize(torch.diff(bridge, dim=1, prepend=bridge[:, :1])),
        ]
        z = torch.cat([torch.stack(terms, 1), self.id(c)[:, :, None].expand(-1, -1, w)], 1)
        mu, lv = self.enc(z).chunk(2, 1)
        if self.training:
            lv = lv.float().clamp(-10.0, 3.0)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
            kl = 0.5 * (lv.exp() + mu.float().square() - lv - 1.0).mean()
        else:
            z = mu
            kl = 0.0
        out = self.dec(z).float()
        votes = torch.stack([bridge, short, mid, wide, v, t], 1)
        y = (out[:, :6].softmax(1) * votes).sum(1)
        return y + out[:, 6] * step, kl


def training(data, cal, split, cfg, k, folder):
    target, obs, weight, ref, steps = data
    t, c = target.shape
    n, w, b = cfg["steps"], cfg["length"], cfg["batch"]
    seed = cfg["seed"] + k
    torch.manual_seed(seed)
    net = Smoother(c, cfg["width"]).cuda()
    opt = torch.optim.AdamW(net.parameters(), weight_decay=0.004, fused=True)
    dst = folder / f"fold{k}.pt"
    start = 0
    if dst.exists():
        state = torch.load(dst, map_location="cuda", weights_only=True)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.cuda.set_rng_state(state["rng"].cpu())
        start = state["step"]
    if start >= n:
        return net.eval()
    ll = np.maximum.accumulate(np.where(np.r_[True, np.diff(split) != 0], np.arange(t), 0))
    rr = np.minimum.accumulate(np.where(np.r_[np.diff(split) != 0, True], np.arange(t) + 1, t)[::-1])[
        ::-1
    ]
    rng = np.random.default_rng(seed)
    events = []
    for a, h, j in cal:
        if split[a] == k or rr[a] - ll[a] < w or h > rr[a] or h - a > w * 0.65:
            continue
        p = int(np.clip((a + h) // 2 - w // 2 + rng.integers(-w // 7, w // 7), ll[a], rr[a] - w))
        events.append((p, a, h, j))
    events = torch.tensor(events, device="cuda", dtype=torch.long)
    print(time.strftime("%F %T"), "fold", k, "examples", len(events), flush=True)
    tick = torch.arange(w, device="cuda")
    net.train()
    for i in range(start, n):
        p, a, h, j = events[torch.randint(0, len(events), (b,), device="cuda")].unbind(1)
        idx = p[:, None] + tick
        original = target[idx, j[:, None]]
        mask = (idx >= a[:, None]) & (idx < h[:, None])
        present = obs[idx, j[:, None]] & ~mask
        weights = weight[idx, j[:, None]] * mask
        gap = h - a
        # Standardize updates so a few high-variance channels do not monopolize the latent code.
        s = steps[j, None]
        opt.param_groups[0]["lr"] = float(
            cfg["lr"] * min(1.0, (i + 1) / 120) * (0.06 + 0.94 * np.cos(0.5 * np.pi * i / n) ** 2)
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            estimate, kl = net(original, present, ref[idx, j[:, None]], s, j)
        residual = (estimate - original) / s
        cutoff = cfg["cutoff"]
        loss0 = cutoff * torch.sqrt(cutoff**2 + residual.square()) - cutoff**2
        err = ((loss0 * weights).sum(1) / gap.float().sqrt()).mean()
        loss = err + cfg["beta"] * kl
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
def predict(net, data, where, split, k, w):
    target, obs, weight, ref, steps = data
    m = obs & ~torch.as_tensor(where, device="cuda")
    t, c = target.shape
    pred = np.zeros((t, c))
    den = np.zeros((t, c))
    starts = np.unique(np.r_[np.arange(0, t - w + 1, w // 3), t - w])
    candidates = starts[np.any(split[starts[:, None] + np.arange(w)] == k, axis=1)]
    a = np.repeat(candidates, c)
    ch = np.tile(np.arange(c), len(candidates))
    tri = np.maximum(0.01, np.sin(np.linspace(0, np.pi, w)) ** 2)
    for i in range(0, len(a), 256):
        jj = ch[i : i + 256]
        rows = a[i : i + 256, None] + np.arange(w)
        j = torch.as_tensor(jj, device="cuda")
        idx = torch.as_tensor(rows, device="cuda")
        y = net(
            target[idx, j[:, None]],
            m[idx, j[:, None]],
            ref[idx, j[:, None]],
            steps[j, None],
            j,
        )[0]
        np.add.at(pred, (rows, jj[:, None]), y.cpu().numpy() * tri)
        np.add.at(den, (rows, jj[:, None]), tri)
    return (pred / np.maximum(den, 0.01))[split == k]


def run(work):
    cfg = json.loads((work / "config.json").read_text())
    folder = Path(cfg["folder"])
    art = Path(cfg["art"])
    x = np.load(work / "dirty.npy")
    ev = Evidence(x, art)
    ts, vlm = consensus.judges(ev)
    pi = np.load(art / "state_r2s.npz")["pi1"]
    good = np.isfinite(x)
    w = np.nan_to_num(0.55 + 0.45 * pi, nan=0.55) * np.where((ts < 0.15) | (vlm > 0), 0.42, 1.0)
    w *= np.where(abs(x - ev.gb) > 3.0 * ev.s, 0.45, 1.0)
    z = (x - ev.m) / ev.s
    step = np.maximum(
        spread(np.diff(z, axis=0)),
        np.nanquantile(abs(np.diff(z, axis=0)), 0.78, axis=0),
    ).clip(0.015, 3.0)
    cal = [
        (f.s, f.e, f.c)
        for f in sc.plan(x, good, "hole", run_id_of(x) + "|" + str(cfg["seed"]), n_per=cfg["per"])
    ]
    val = np.zeros_like(good)
    for f in sc.plan(x, good, "hole", run_id_of(x) + "|conditional", n_per=132):
        val[f.s : f.e, f.c] = True

    def tensor(v):
        return torch.as_tensor(v, device="cuda", dtype=torch.float32)

    data = (
        tensor(np.nan_to_num(z).clip(-20, 20)),
        torch.as_tensor(good, device="cuda"),
        tensor(w),
        tensor(make_features(z)),
        tensor(step),
    )
    split = np.arange(len(x)) // min(cfg["segment"], len(x) // 5) % 2
    flat = mv.eval_masks(ev, x, good, good, False)["flat"]
    masks = dict(missing=np.zeros_like(val), cal=val, flat=flat)
    outputs = {name: np.zeros_like(x) for name in masks}
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    for k in (0, 1):
        net = training(data, cal, split, cfg, k, folder)
        for name, m in masks.items():
            outputs[name][split == k] = predict(net, data, m, split, k, cfg["length"])
    raw = {key: (v * ev.s + ev.m).astype("float32") for key, v in outputs.items()}
    tmp = folder / "working.npz"
    np.savez(tmp, **raw)
    tmp.replace(folder / "pred.npz")
    print("finished", torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
