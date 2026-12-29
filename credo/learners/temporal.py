"""Learn a per-series variational denoiser and fault posterior from the CREDO self-checks.

Windows are split in time. Each target signal is predicted from its own trajectory,
local increment process and simultaneous innovations of all the other channels.
"""

from pathlib import Path
import sys, json, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import uniform_filter1d


from credo.learners import masked as mv
from credo.manifold.part_c2 import selfcheck_common as sc
from credo.manifold.pipeline import run_id_of
from credo.proposals.repair import Evidence
from credo.learners.consensus import judges

TYPES = ("spike", "level", "ramp", "noise", "stuck", "splice", "shift")


class RepairNet(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(15, w, 1),
            *[mv.Block(w, d) for d in (1, 2, 4, 8, 16, 32, 64, 128, 1)],
            nn.Conv1d(w, 48, 1),
        )
        self.decode = nn.Sequential(
            nn.Conv1d(24, w, 1),
            mv.Block(w, 1),
            mv.Block(w, 4),
            nn.Conv1d(w, len(TYPES) + 2, 1),
        )

    def forward(self, x, ref, fast, step, obs):
        def smooth(k):
            return F.avg_pool1d(x[:, None], k, 1, k // 2, count_include_pad=False)[:, 0]

        def natural(v):
            return torch.asinh(v).clamp(-4, 4)

        dx = x - torch.roll(x, 1, 1)
        dy = x - torch.roll(x, -1, 1)
        inp = torch.stack(
            [
                natural(x),
                natural(ref),
                natural(x - ref),
                natural(dx),
                natural(dy),
                natural(dx / step),
                natural(dy / step),
                natural((x - smooth(5)) / step),
                natural((x - smooth(17)) / step),
                natural((x - smooth(65)) / step),
                natural(x - smooth(193)),
                natural((x - smooth(33) - fast) / step),
                natural(fast / step),
                step.log().expand_as(x),
                obs,
            ],
            1,
        )
        mu, lv = self.encoder(inp).chunk(2, 1)
        if self.training:
            lv = lv.float().clamp(-10, 3)
            z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
            kl = 0.5 * (lv.exp() - 1 - lv + mu.float().square()).mean()
        else:
            z = mu
            kl = 0.0
        y = self.decode(z).float()
        return y[:, 0], y[:, 1:], kl


def regress(z):
    a = np.clip(z, -4, 4)
    gram = a.T @ a / len(a)
    inv = np.linalg.inv(gram + np.diag(np.maximum(np.diag(gram) * 0.06, 0.0002)))
    cof = -inv / np.diag(inv)
    np.fill_diagonal(cof, 0.0)
    return a @ cof


def library(base, fold, xid, cfg, k):
    """Reuse the native seeder, with splice and shift sources confined to the training fold."""
    T, C = base.shape
    W = cfg["length"]
    tr = np.broadcast_to((fold != k)[:, None], base.shape)
    rng = np.random.default_rng(cfg["seed"] + k)
    begin = np.maximum.accumulate(np.where(np.r_[True, np.diff(fold) != 0], np.arange(T), 0))
    end = np.minimum.accumulate(np.where(np.r_[np.diff(fold) != 0, True], np.arange(T) + 1, T)[::-1])[
        ::-1
    ]
    arrays = []
    for i, kind in enumerate(TYPES):
        key = xid + "|agent|" + str(k) + cfg.get("key", "")
        faults = sc.plan(base, tr, kind, key, n_per=cfg.get("per_kind", {}).get(kind, cfg["per"]))
        block = np.zeros((len(faults), W), np.float32)
        mask = np.zeros((len(faults), W), np.int8)
        index = np.zeros((len(faults), 2), np.int32)
        count = 0
        for f in faults:
            l, h, c = f.s, f.e, f.c
            a = begin[l]
            b = end[l]
            if b - a < W:
                continue
            t = int(np.clip(rng.integers(l, h) - rng.integers(W // 5, 4 * W // 5), a, b - W))
            if f.kind == "splice":
                context = np.r_[base[l:h, c], base[f.src : f.src + h - l, c]]
                ff = sc.Fault(kind, 0, 0, h - l, src=h - l, meta=f.meta)
                faulted = sc.apply(context[:, None], [ff])[0][: h - l, 0]
            elif f.kind == "shift":
                off = int(f.amp)
                start = min(l, l + off)
                stop = max(h, h + off)
                ff = sc.Fault(kind, 0, l - start, h - start, amp=f.amp)
                faulted = sc.apply(base[start:stop, c, None], [ff])[0][l - start : h - start, 0]
            else:
                ff = sc.Fault(kind, 0, 0, h - l, amp=f.amp, seed=f.seed)
                faulted = sc.apply(base[l:h, c, None], [ff], rel=key + "|" + str(c))[0][:, 0]
            left = max(t, l)
            right = min(t + W, h)
            index[count] = [t, c]
            block[count, left - t : right - t] = faulted[left - l : right - l] - base[left:right, c]
            mask[count, left - t : right - t] = i + 1
            count += 1
        arrays.append((index[:count], block[:count], mask[:count]))
    return [torch.as_tensor(np.concatenate(items), device="cuda") for items in zip(*arrays)]


def train(inputs, base, fold, xid, cfg, k):
    torch.manual_seed(cfg["seed"] + k)
    if cfg.get("episode"):
        from credo.learners.episode import Episode

        net = Episode(cfg["width"]).cuda()
    elif cfg.get("context"):
        from credo.learners.context_vae import Context

        net = Context(cfg["width"]).cuda()
    else:
        net = RepairNet(cfg["width"]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.003, fused=True)
    B, W, n = cfg["batch"], cfg["length"], cfg["steps"]
    dst = Path(cfg["folder"]) / f"fold{k}.pt"
    start = 0
    if dst.exists():
        v = torch.load(dst, map_location="cuda", weights_only=True)
        net.load_state_dict(v["model"])
        opt.load_state_dict(v["optimizer"])
        torch.cuda.set_rng_state(v["rng"].cpu())
        start = v["step"]
    if start >= n:
        return net.eval()
    idx, shock, kind = library(base, fold, xid, cfg, k)
    print(time.strftime("%F %T"), "fold", k, "events", len(idx), flush=True)
    tick = torch.arange(W, device="cuda")
    obs, ref, fast, step, target, trust = inputs
    net.train()
    for i in range(start, n):
        j = torch.randint(len(idx), (B,), device="cuda")
        rows = idx[j, 0, None] + tick
        c = idx[j, 1, None].long()
        delta = shock[j]
        cls = kind[j].long()
        clean = target[rows, c]
        # A subset remains unmodified. The model is penalized for repairs there.
        active = torch.rand(B, 1, device="cuda") > 0.13
        delta = delta * active
        cls = cls * active
        sign = 1.0
        if cfg.get("context"):
            sign = torch.where(torch.rand(B, 1, device="cuda") < 0.5, -1.0, 1.0)
            sign = sign * (0.85 + 0.30 * torch.rand(B, 1, device="cuda"))
            flip = torch.rand(B, 1, device="cuda") < 0.5
            rows = torch.where(flip, rows.flip(1), rows)
            clean = target[rows, c]
            delta = torch.where(flip, delta.flip(1), delta) * sign
            cls = torch.where(flip, cls.flip(1), cls)
        y = (clean * sign if cfg.get("context") else clean) + delta
        weight = trust[rows, c]
        opt.param_groups[0]["lr"] = float(
            cfg["lr"] * min(1.0, (i + 1) / 180) * (0.06 + 0.94 * np.cos(0.5 * np.pi * i / n) ** 2)
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred, logits, kl = net(y, ref[rows, c] * sign, fast[rows, c] * sign, step[c], obs[rows, c])
        difference = pred + delta
        correct = (torch.sqrt(0.04 + difference.square()) - 0.2) * weight
        ce = F.cross_entropy(logits, cls, reduction="none") * weight
        if cfg.get("context") or cfg.get("episode"):
            cutoff = cfg["cutoff"]
            correct = (torch.sqrt(cutoff**2 + difference.square()) - cutoff) * weight
            loss = correct.mean() + cfg["cls"] * ce.mean() + cfg["beta"] * kl
        else:
            loss = correct.mean() + 0.24 * ce.mean() + cfg["beta"] * kl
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
                "residual",
                round(correct.mean().item(), 6),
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
def infer(net, x, inputs, W):
    T, C = x.shape
    obs, ref, fast, step = inputs[:4]
    starts = np.unique(np.r_[np.arange(0, T - W + 1, W // 4), T - W])
    t = np.repeat(starts, C)
    cols = np.tile(np.arange(C), len(starts))
    tri = np.maximum(0.02, np.sin(np.linspace(0, np.pi, W)) ** 2)[:, None]
    out = np.zeros((T, C, len(TYPES) + 2), np.float32)
    norm = np.zeros((T, C, 1), np.float32)
    for j in range(0, len(t), 128):
        rows = torch.as_tensor(t[j : j + 128, None] + np.arange(W), device=x.device)
        cc = torch.as_tensor(cols[j : j + 128, None], device=x.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            delta, logits, _ = net(x[rows, cc], ref[rows, cc], fast[rows, cc], step[cc], obs[rows, cc])
        pred = torch.cat([delta[:, None], logits.softmax(1)], 1).transpose(1, 2).cpu().numpy()
        for i, c, q in zip(t[j : j + 128], cols[j : j + 128], pred):
            out[i : i + W, c] += q * tri
            norm[i : i + W, c] += tri
    return out / norm


def run(wd):
    cfg = json.loads((wd / "config.json").read_text())
    art = Path(cfg["art"])
    dst = Path(cfg["folder"])
    x = np.load(wd / "dirty.npy")
    ev = Evidence(x, art)
    y = np.load(next(art.glob("repaired_centred_*.npy")))
    T, C = x.shape
    obs = np.isfinite(x)
    ts, vlm = judges(ev)
    pi = np.load(art / "state_r2s.npz")["pi1"]
    trust = np.clip(np.nan_to_num(pi, nan=0.4), 0.20, 1.0) * np.where(ts < 0.5, 0.60, 1.0)
    trust *= np.where(vlm > 0, 0.60, 1.0) * np.where(obs, 1.0, 0.25)
    base = np.clip((y - ev.m) / ev.s, -12, 12)
    z = np.where(obs, np.clip((x - ev.m) / ev.s, -12, 12), base)
    step = np.maximum(0.02, np.nanquantile(abs(np.diff(z, axis=0)), 0.70, axis=0))
    fixed = regress(z)
    high = regress(z - uniform_filter1d(z, 33, axis=0))
    cols = np.arange(C)
    if cfg.get("episode"):
        from credo.learners.tail import bound

        state, floor, _ = bound(ev)
        cols = np.flatnonzero(state)
        if not len(cols):
            np.savez(dst / "pred.npz", channels=cols)
            return
        u = (ev.m - floor) / ev.s
        z, base = [(arr + u)[:, cols] for arr in (z, base)]
        obs, fixed, high, trust = [v[:, cols] for v in (obs, fixed, high, trust)]
        step = step[cols]
        C = len(cols)
    inputs = [
        torch.as_tensor(v, dtype=torch.float32, device="cuda")
        for v in [obs, fixed, high, step, base, trust]
    ]
    zz = torch.as_tensor(z, dtype=torch.float32, device="cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    fold = np.arange(T) // min(cfg.get("segment", 2048), T // 4) % 2
    buff = np.zeros((T, C, len(TYPES) + 2), np.float32)
    for k in (0, 1):
        net = train(inputs, base, fold, run_id_of(x), cfg, k)
        preds = infer(net, zz, inputs, cfg["length"])
        buff[fold == k] = preds[fold == k]
    temp = dst / "working.npz"
    extra = dict(channels=cols) if cfg.get("episode") else {}
    np.savez(temp, delta=buff[:, :, 0], prob=buff[:, :, 1:].astype(np.float16), **extra)
    temp.replace(dst / "pred.npz")
    print("saved", dst, "peak", torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
