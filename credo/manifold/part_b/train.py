"""CREDO B3/B4: loss and training of one HVAE (spec 'B3 损失', 'B4 训练').

Loss per batch (all sums over the batch, divided by B*W*C for numerics -- the relative weights are the spec's):
  sum_{t,c} pi m rho_1(x - g)            hidden (m) & available cells; DISC channels: cross-entropy to the nearest level
  + 0.3 sum_{(t,c) in T} rho_1(xt - g)   only when Xtilde is given (finite Xtilde cells; S1: absent)
  + beta * sum_l n_l sum_d max(0.1, KLbar_{l,d})
where KLbar_{l,d} is the batch/position/unit mean KL per latent element of dim d of layer l and n_l the number of latent
elements per dim in a window (free bits = 0.1 nat per dim, per latent element). beta rises linearly 0 -> gamma = 0.1 over
the first 5 epochs.
Training: 512 windows per epoch (start drawn with probability proportional to the window mean of pi * allowed), 30 epochs,
batch 16, AdamW lr 1e-3 (weight decay 1e-2) with cosine decay to 0, gradient-norm clip 10 (safety only). Active units =
latent dims whose mean KL per element over the last epoch is >= 0.01 nat.

The training reader (WindowSampler) is built from np.where(allowed, X, NaN): a not-allowed cell's value is never read
after construction, and window probabilities, BOUND ranges and losses are computed from allowed cells only.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from .. import seeds  # noqa: E402
from ..common import BOUND, CONT, DISC  # noqa: E402
from .hvae import HVAE, HVAE_DEFAULTS, LAYERS  # noqa: E402
from .masks import _adjacency, add_input_noise, sample_train_mask  # noqa: E402

TRAIN_DEFAULTS = dict(
    windows_per_epoch=512,
    epochs=30,
    batch=16,
    lr=1e-3,
    weight_decay=1e-2,
    warmup_epochs=5,
    gamma=0.1,
    free_bits=0.1,
    huber_delta=1.0,
    w_tsfm=0.3,
    active_thr=0.01,
    clip=10.0,
    min_bound_cells=16,
)


def set_determinism():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


class WindowSampler:
    """The training reader. Only allowed & observed & weight > 0 cells are kept (others -> NaN / weight 0); the source
    array is not retained. Windows of length W; a series shorter than W is padded with unavailable cells.
    """

    def __init__(self, X, allowed, weight, W, Xtilde=None):
        allowed = np.asarray(allowed, bool)
        Xa = np.where(allowed, np.asarray(X, np.float64), np.nan)
        wa = np.where(allowed, np.asarray(weight, np.float64), 0.0)
        avail = np.isfinite(Xa) & np.isfinite(wa) & (wa > 0)
        T, C = Xa.shape
        self.T, self.C, self.W = T, C, int(W)
        Tp = max(T, self.W)
        self.x = np.zeros((Tp, C), np.float32)
        self.x[:T][avail] = Xa[avail]
        self.avail = np.zeros((Tp, C), bool)
        self.avail[:T] = avail
        self.w = np.zeros((Tp, C), np.float32)
        self.w[:T][avail] = wa[avail]
        self.xt = None
        if Xtilde is not None:
            xt = np.asarray(Xtilde, np.float64)
            self.xt = np.full((Tp, C), np.nan, np.float32)
            self.xt[:T] = np.where(np.isfinite(xt), xt, np.nan)
        rs = self.w.astype(np.float64).sum(1)
        cs = np.concatenate([[0.0], np.cumsum(rs)])
        ws = cs[self.W :] - cs[: -self.W]  # window sums, one per start 0..Tp-W
        self.p = ws / ws.sum() if ws.sum() > 0 else np.full(len(ws), 1.0 / len(ws))

    def sample_starts(self, rng, n):
        return rng.choice(len(self.p), size=int(n), replace=True, p=self.p)

    def get(self, starts):
        idx = np.asarray(starts)[:, None] + np.arange(self.W)[None]
        xt = None if self.xt is None else self.xt[idx]
        return self.x[idx], self.avail[idx], self.w[idx], xt

    def bounds(self, anchor=None, min_cells=16):
        """per-channel [lo, hi] of the available training cells (restricted to `anchor` when it has enough cells)"""
        lo, hi = np.full(self.C, np.nan), np.full(self.C, np.nan)
        for c in range(self.C):
            m = self.avail[: self.T, c]
            if anchor is not None:
                ma = m & np.asarray(anchor, bool)[:, c]
                if ma.sum() >= min_cells:
                    m = ma
            if m.any():
                v = self.x[: self.T, c][m]
                lo[c], hi[c] = float(v.min()), float(v.max())
        return lo, hi


def cell_loss(model, out, x, delta=1.0):
    """per-cell loss (B,W,C): Huber on the mean; cross-entropy (nearest level) on DISC channels"""
    L = F.huber_loss(out["mean"], x, reduction="none", delta=delta)
    if model.n_disc and out.get("disc_logits_t") is not None:
        idx = model.nearest_level(x)  # (B,W,nd), all DISC channels in order
        lt = out["disc_logits_t"]  # (B,nd,W,K)
        logp = F.log_softmax(lt, -1)
        ce = -(logp * F.one_hot(idx.permute(0, 2, 1), lt.shape[-1]).to(lt.dtype)).sum(-1)  # (B,nd,W)
        L = L.index_copy(2, model.disc_chan, ce.permute(0, 2, 1))
    return L


def free_bits_term(out, lam):
    tot = 0.0
    for kd, n in zip(out["kl_dims"], out["kl_n"]):
        if n > 0 and kd.numel():
            tot = tot + n * torch.clamp(kd, min=lam).sum()
    return tot


def train_model(ctx, allowed, weight, seed_tag, device, cfg=None, Xtilde=None):
    """Train one HVAE on the cells in `allowed` weighted by `weight` (= pi). Returns (model on `device` in eval mode, info)
    with info JSON-serialisable: seconds, final_loss, loss_curve (per epoch), active_units (per layer z64, z16, z4, z1),
    kl_per_dim, n_params, gpu_peak_mb, seed, cfg, model_args (rebuild: hvae.build_from_state(state_dict, **model_args)).
    `device`: e.g. "cuda:0" / "cpu". The model holds everything it needs (types, levels, groups, bounds) as buffers.
    """
    t0 = time.time()
    cfg = {**TRAIN_DEFAULTS, **HVAE_DEFAULTS, **(cfg or {})}
    seed, rng = seeds.reset(ctx.run_id, "part_b.train", seed_tag)
    set_determinism()
    dev = torch.device(device)
    if dev.type == "cuda":
        (torch.zeros(1, device=dev), torch.cuda.reset_peak_memory_stats(dev))
    C, W = ctx.C, int(cfg["W"])
    sampler = WindowSampler(ctx.X, allowed, weight, W, Xtilde)
    lo, hi = sampler.bounds(getattr(ctx, "train_anchor", None), cfg["min_bound_cells"])
    mcfg = {k: cfg[k] for k in HVAE_DEFAULTS}
    mcfg.update(bound_lo=lo, bound_hi=hi)
    if getattr(ctx, "isolated", None) is not None:
        mcfg["isolated"] = np.asarray(ctx.isolated, bool)
    ctype = ctx.ctype if ctx.ctype is not None else np.full(C, CONT)
    group = ctx.group if ctx.group is not None else np.zeros(C, int)
    model = HVAE(C, ctype, group, ctx.levels, mcfg).to(dev)
    adj = _adjacency(ctx.partners, C)

    E, nw, bs = int(cfg["epochs"]), int(cfg["windows_per_epoch"]), int(cfg["batch"])
    spe = int(math.ceil(nw / bs))
    total, warm = E * spe, max(1, int(cfg["warmup_epochs"]) * spe)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: 0.5 * (1.0 + math.cos(math.pi * min(k, total) / total))
    )
    gamma, lam, delta, wt = (
        float(cfg["gamma"]),
        float(cfg["free_bits"]),
        float(cfg["huber_delta"]),
        float(cfg["w_tsfm"]),
    )

    curve, step, nonfinite = [], 0, 0
    kl_acc = None
    model.train()
    for ep in range(E):
        starts = sampler.sample_starts(rng, nw)
        agg = dict(loss=0.0, recon=0.0, wsum=0.0, kl=np.zeros(4), n=0)
        kl_ep = [np.zeros(d) for d in model.zd]
        for b0 in range(0, nw, bs):
            xs, av, ws, xts = sampler.get(starts[b0 : b0 + bs])
            B = len(xs)
            hid = np.stack([sample_train_mask(rng, W, C, adj=adj) for _ in range(B)])
            venc = av & ~hid
            noise = np.stack([add_input_noise(rng, xs[i], venc[i]) - xs[i] for i in range(B)])
            x_t = torch.from_numpy(xs).to(dev)
            out = model(x_t, torch.from_numpy(venc).to(dev), noise=torch.from_numpy(noise).to(dev))
            beta = gamma * min(1.0, step / warm)
            Lc = cell_loss(model, out, x_t, delta)
            wm = torch.from_numpy(ws * (hid & av)).to(dev)
            recon = (wm * Lc).sum()
            loss = recon + beta * free_bits_term(out, lam)
            if xts is not None:
                fin = np.isfinite(xts)
                if fin.any():
                    xt_t = torch.from_numpy(np.where(fin, xts, 0.0).astype(np.float32)).to(dev)
                    lt = F.huber_loss(out["mean"], xt_t, reduction="none", delta=delta)
                    loss = loss + wt * (torch.from_numpy(fin).to(dev).float() * lt).sum()
            loss = loss / (B * W * C)
            opt.zero_grad(set_to_none=True)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
                opt.step()
            else:
                nonfinite += 1
            sched.step()
            step += 1
            agg["loss"] += float(loss.detach()) * B
            agg["recon"] += float(recon.detach())
            agg["wsum"] += float(wm.sum())
            agg["kl"] += np.array([float(k.detach()) for k in out["kl"]]) * B
            agg["n"] += B
            for i, kd in enumerate(out["kl_dims"]):
                if kd.numel():
                    kl_ep[i] += kd.detach().double().cpu().numpy() * B
        n = max(agg["n"], 1)
        curve.append(
            dict(
                epoch=ep,
                loss=round(agg["loss"] / n, 6),
                recon_per_hidden_cell=round(agg["recon"] / max(agg["wsum"], 1e-9), 6),
                kl=[round(v, 4) for v in (agg["kl"] / n).tolist()],
                beta=round(beta, 5),
            )
        )
        kl_acc = [k / n for k in kl_ep]
    model.eval()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    thr = float(cfg["active_thr"])
    active = [
        int((k >= thr).sum()) if (i == 0 or i == 3 or model.G > 0) else 0 for i, k in enumerate(kl_acc)
    ]
    info = dict(
        seconds=round(time.time() - t0, 2),
        final_loss=curve[-1]["loss"] if curve else None,
        loss_curve=curve,
        active_units=active,
        active_units_of=[int(d) if (i in (0, 3) or model.G > 0) else 0 for i, d in enumerate(model.zd)],
        kl_per_dim={LAYERS[i]: [round(float(v), 5) for v in k] for i, k in enumerate(kl_acc)},
        n_params=model.n_params(),
        n_groups=int(model.G),
        n_disc=int(model.n_disc),
        n_steps=step,
        nonfinite_steps=nonfinite,
        seed=int(seed),
        seed_tag=str(seed_tag),
        gpu_peak_mb=(
            round(torch.cuda.max_memory_allocated(dev) / 2**20, 1) if dev.type == "cuda" else 0.0
        ),
        cfg={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in cfg.items()},
        model_args=dict(init_args=model.init_args, cfg=model.cfg),
    )  # hvae.build_from_state(sd, **model_args)
    del opt, sched, sampler
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return model, info
