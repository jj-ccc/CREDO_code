"""Cross-fitted variational posterior with peer-conditioned proposals and local state features.

Sample target perturbations from the CREDO seeder on the v9 posterior means.
The peer forecasts do not change when perturbing the target.
"""

from pathlib import Path
import sys, time, json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


from credo.manifold.pipeline import run_id_of
from credo.proposals.repair import Evidence
from credo.learners import temporal, masked, consensus


def avg(x, k):
    return F.avg_pool1d(x[:, None], k, 1, k // 2, count_include_pad=False)[:, 0]


class Conditional(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv1d(40, w, 1),
            *[masked.Block(w, d) for d in (1, 2, 4, 8, 16, 32, 64, 128, 1, 4)],
            nn.Conv1d(w, 64, 1),
        )
        self.decode = nn.Sequential(
            nn.Conv1d(32, w, 1),
            masked.Block(w, 1),
            masked.Block(w, 5),
            masked.Block(w, 1),
            nn.Conv1d(w, 16, 1),
        )

    def forward(self, x, ref, fast, stats, obs):
        step, lo, hi, sigma, freq = stats.unbind(-1)
        dx = torch.diff(x, dim=1, prepend=x[:, :1])
        du = torch.diff(ref, dim=1, prepend=ref[:, :1])
        z = x - ref
        turn = x - avg(x, 5)
        local = x - avg(x, 97)
        equal = torch.exp(-abs(dx) / 0.01)
        f = [
            x,
            ref,
            z,
            dx / step,
            du / step,
            z / sigma,
            turn / step,
            local / step,
            fast / step,
            (local - fast) / step,
            obs,
            step.log().expand_as(x),
            sigma.log().expand_as(x),
            (x - lo) / step,
            (x - hi) / step,
            freq.expand_as(x),
        ]
        for n in (7, 25, 65, 161):
            high = x - avg(x, n)
            peer = ref - avg(ref, n)
            f.extend(
                [
                    high / step,
                    (high - peer) / step,
                    avg(abs(dx) / step, n),
                    avg(z / sigma, n),
                    avg(equal, n),
                    avg(torch.tanh(dx / step) * torch.tanh(du / step), n),
                ]
            )
        features = torch.asinh(torch.stack(f, 1)).clip(-5, 5)
        h, lv = self.encode(features).chunk(2, 1)
        kl = 0.0
        if self.training:
            lv = lv.float().clip(-10.0, 1.0)
            kl = 0.5 * (lv.exp() + h.float().square() - 1.0 - lv).mean()
            h = h + torch.randn_like(h) * torch.exp(0.5 * lv)
        out = self.decode(h).float()
        # Directions are available from both the conditional level and its innovations.
        sources = torch.stack([-z, fast - local, -turn, avg(x, 45) - x, avg(x, 149) - x, lo - x], 1)
        weights = torch.softmax(torch.cat([out[:, 1:7], torch.full_like(out[:, :1], 1.5)], 1), 1)
        raw = out[:, 0] + (sources * weights[:, :6]).sum(1)
        return raw * torch.sigmoid(out[:, 7]), out[:, 8:], kl


def train(inputs, base, fold, xid, cfg, k):
    B, W, N = cfg["batch"], cfg["length"], cfg["steps"]
    torch.manual_seed(cfg["seed"] + k)
    net = Conditional(cfg["width"]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], fused=True, weight_decay=0.004)
    dst = Path(cfg["folder"]) / f"fold{k}.pt"
    begin = 0
    if dst.exists():
        v = torch.load(dst, map_location="cuda", weights_only=True)
        begin = v["step"]
        net.load_state_dict(v["model"])
        opt.load_state_dict(v["optimizer"])
        torch.cuda.set_rng_state(v["rng"].cpu())
    if begin >= N:
        return net.eval()
    idx, shock, kind = temporal.library(base, fold, xid, cfg, k)
    print(time.strftime("%F %T"), "fold", k, "faults", len(idx), flush=True)
    tick = torch.arange(W, device="cuda")
    obs, ref, fast, stats, target, trust = inputs
    for i in range(begin, N):
        j = torch.randint(len(idx), (B,), device="cuda")
        rows = idx[j, 0, None] + tick
        c = idx[j, 1, None].long()
        reverse = torch.rand(B, 1, device="cuda") < 0.5
        rows = torch.where(reverse, rows.flip(1), rows)
        active = torch.rand(B, 1, device="cuda") > cfg["negative"]
        delta = torch.where(reverse, shock[j].flip(1), shock[j]) * active
        label = torch.where(reverse, kind[j].flip(1), kind[j]).long() * active
        weight = trust[rows, c]
        opt.param_groups[0]["lr"] = float(
            cfg["lr"] * min(1.0, (i + 1) / 200) * (0.06 + 0.94 * np.cos(0.5 * np.pi * i / N) ** 2)
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred, logits, kl = net(
                target[rows, c] + delta,
                ref[rows, c],
                fast[rows, c],
                stats[c],
                obs[rows, c],
            )
        err = pred + delta
        # Huber with a larger knee in units of the robust channel scale.
        loss = F.smooth_l1_loss(err, torch.zeros_like(err), reduction="none", beta=cfg["beta"]) * weight
        ce = F.cross_entropy(logits, label, reduction="none") * weight
        total = loss.mean() + cfg["class_weight"] * ce.mean() + 0.0012 * kl
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (i + 1) % 400 == 0 or i + 1 == N:
            print(
                time.strftime("%F %T"),
                "fold",
                k,
                "step",
                i + 1,
                "loss",
                round(total.item(), 6),
                flush=True,
            )
            masked.save(
                dict(
                    model=net.state_dict(),
                    optimizer=opt.state_dict(),
                    step=i + 1,
                    rng=torch.cuda.get_rng_state(),
                ),
                dst,
            )
    return net.eval()


def run(wd):
    cfg = json.loads((wd / "config.json").read_text())
    dst = Path(cfg["folder"])
    x = np.load(wd / "dirty.npy")
    ev = Evidence(x, cfg["art"])
    ts, vlm = consensus.judges(ev)
    y = np.load(cfg["base"])
    base = ((y - ev.m) / ev.s).clip(-23, 23)
    z = np.where(np.isfinite(x), ((x - ev.m) / ev.s).clip(-23, 23), base)
    with np.load(cfg["joint"]) as q:
        ref = q["mean"]
    with np.load(cfg["innovation"]) as q:
        fast = q["mean"]
    step = np.maximum(0.015, np.quantile(abs(np.diff(base, axis=0)), 0.73, axis=0))
    sigma = np.maximum(0.035, np.quantile(abs(base - ref), 0.70, axis=0))
    lo, hi = np.percentile(base, [8, 92], axis=0)
    freq = np.mean(abs(np.diff(base, axis=0)) < 0.01, axis=0)
    stats = np.stack([step, lo, hi, sigma, freq], 1)
    trust = (
        np.where(ts < 0.45, 0.80, 1.0)
        * np.where(vlm > 0, 0.72, 1.0)
        * np.where(np.isfinite(x), 1.0, 0.28)
    )
    trust *= np.where(abs(y - x) > 0.2 * ev.s, 0.75, 1.0)
    inputs = [
        torch.as_tensor(v, dtype=torch.float32, device="cuda")
        for v in (np.isfinite(x), ref, fast, stats, base, trust)
    ]
    xx = torch.as_tensor(z, dtype=torch.float32, device="cuda")
    n, p = x.shape
    fold = np.arange(n) // min(cfg["segment"], n // 4) % 2
    buff = np.empty((n, p, 9), np.float32)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    for k in (0, 1):
        net = train(inputs, base, fold, run_id_of(x), cfg, k)
        buff[fold == k] = temporal.infer(net, xx, inputs, cfg["length"])[fold == k]
    temp = dst / "working.npz"
    np.savez(temp, delta=buff[:, :, 0], prob=buff[:, :, 1:].astype(np.float16))
    temp.replace(dst / "pred.npz")
    print("saved", dst, torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
