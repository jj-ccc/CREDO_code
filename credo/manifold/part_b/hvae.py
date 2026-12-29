import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from ..common import BOUND, CONT, COUNT, DISC  # noqa: E402,F401

HVAE_DEFAULTS = dict(
    W=1024,
    emb=8,
    h1=24,
    h2=64,
    h3=128,
    h4=160,
    hd=96,
    hc=32,
    z64=8,
    z16=4,
    z4=4,
    z1=2,
    ckpt=True,
    ckpt_min_rows=512 * 1024,  # checkpoint chunk (rows x W) of stride-1/4 parts (training)
    bound_margin=0.02,
    ls_min=-6.0,
    ls_max=3.0,
    anchor="interp",
    anchor_k=5,
)  # visible-data anchor of the non-DISC heads ("none" = pure B1)
LAYERS = ("z64", "z16", "z4", "z1")


def up(x, f):
    """nearest upsampling along the last axis (expand + reshape: deterministic backward)"""
    if f == 1:
        return x
    return x.unsqueeze(-1).expand(*x.shape, f).reshape(*x.shape[:-1], x.shape[-1] * f)


def _conv(i, o, k=3, d=1):
    return nn.Conv1d(i, o, k, padding=d * (k - 1) // 2, dilation=d)


class ResBlock(nn.Module):
    """residual TCN block: for d in dilations: x = x + W1x1(gelu(Wk3_d(gelu(x)))); output convs zero-initialised"""

    def __init__(self, h, dils=(1, 2, 4)):
        super().__init__()
        self.c = nn.ModuleList([_conv(h, h, 3, d) for d in dils])
        self.o = nn.ModuleList([nn.Conv1d(h, h, 1) for _ in dils])
        for o in self.o:
            nn.init.zeros_(o.weight)
            nn.init.zeros_(o.bias)

    def forward(self, x):
        for c, o in zip(self.c, self.o):
            x = x + o(F.gelu(c(F.gelu(x))))
        return x


def rows_ck(fn, x, rows):
    """apply a row-independent fn in activation-checkpointed chunks of <= rows rows (deterministic slicing / cat)"""
    if x.shape[0] <= rows:
        return checkpoint(fn, x, use_reentrant=False)
    return torch.cat(
        [checkpoint(fn, x[i : i + rows], use_reentrant=False) for i in range(0, x.shape[0], rows)], 0
    )


def _level(h):
    return nn.Sequential(ResBlock(h), ResBlock(h))


def _head(i, h, o):
    return nn.Sequential(_conv(i, h, 3), nn.GELU(), _conv(h, o, 3))


def _masked_median(v, valid):
    """v, valid (N,W,k) -> (median of the valid entries (mean of the two middle ones; 1e30 when none), count)"""
    k = v.shape[-1]
    s = torch.sort(
        torch.where(valid, v, torch.full((), 1e30, dtype=v.dtype, device=v.device)), -1
    ).values
    m = valid.sum(-1, keepdim=True)
    lo = (m - 1).clamp(min=0) // 2
    hi = (m // 2).clamp(max=k - 1)
    return (0.5 * (torch.gather(s, -1, lo) + torch.gather(s, -1, hi))).squeeze(-1), m.squeeze(-1)


def visible_anchor(e, vis, k=5):
    """Robust interpolation of e from visible cells; e, vis (N, W); reads e only at visible cells.
    Visible t: median of e over the k visible cells centred on t (in visible order) -- a median-filtered copy (a single
    spike is not copied, a level change is). Hidden t: lL = median of e over the k nearest visible cells before t, placed
    at the centre position of those cells, lR likewise after t; linear interpolation between the two centres (exact for a
    locally linear e); one side only -> that side's level (no extrapolated slope); no visible cell -> 0.
    """
    N, W = e.shape
    dev = e.device
    vi = vis.long()
    r = torch.cumsum(vi, -1)  # visible cells at positions <= t
    n = r[:, -1:]
    r0 = r - vi  # visible cells at positions < t
    order = torch.argsort(
        (~vis).to(torch.int8), dim=-1, stable=True
    )  # visible positions first, in time order
    ec = torch.gather(torch.where(vis, e, torch.zeros_like(e)), -1, order)
    ar = torch.arange(k, device=dev)

    def med(idx, valid):
        v = torch.gather(ec, -1, idx.clamp(0, W - 1).reshape(N, W * k)).view(N, W, k)
        return _masked_median(v, valid)

    iC = (r - 1)[..., None] + (ar - k // 2)
    mC, _ = med(iC, (iC >= 0) & (iC < n[..., None]))
    iL = (r - 1)[..., None] - ar
    mL, nL = med(iL, iL >= 0)
    iR = r0[..., None] + ar
    mR, nR = med(iR, iR < n[..., None])
    pL = torch.gather(order, -1, (r - 1 - (nL - 1).clamp(min=0) // 2).clamp(0, W - 1))
    pR = torch.gather(order, -1, (r0 + (nR - 1).clamp(min=0) // 2).clamp(0, W - 1))
    t = torch.arange(W, device=dev)[None]
    w = ((t - pL).to(e.dtype) / (pR - pL).clamp(min=1).to(e.dtype)).clamp(0, 1)
    hasL, hasR = nL > 0, nR > 0
    zero = torch.zeros_like(mL)
    hid = torch.where(
        hasL & hasR, mL + (mR - mL) * w, torch.where(hasL, mL, torch.where(hasR, mR, zero))
    )
    return torch.where(vis, mC, hid)


def dev_of(t):
    return t.device


def kl_std(mu, ls):
    return 0.5 * (mu * mu + torch.exp(2 * ls) - 1.0) - ls


def kl_res(dmu, dls, ls_p):
    return 0.5 * (dmu * dmu * torch.exp(-2 * ls_p) + torch.exp(2 * dls) - 1.0) - dls


class Encoder(nn.Module):
    def __init__(self, cin, h1, h2, h3, h4):
        super().__init__()
        self.stem = _conv(cin, h1, 3)
        self.l0 = _level(h1)
        self.d1 = nn.Conv1d(h1, h2, 4, stride=4)
        self.l1 = _level(h2)
        self.d2 = nn.Conv1d(h2, h3, 4, stride=4)
        self.l2 = _level(h3)
        self.d3 = nn.Conv1d(h3, h4, 4, stride=4)
        self.l3 = _level(h4)

    def stage0(self, x):
        return self.l0(self.stem(x))

    def stage1(self, x):
        return self.l1(self.d1(x))

    def forward(self, x, rows=None):
        """rows: None, or the row-chunk size for activation checkpointing of the stride-1 and stride-4 stages"""
        e1 = self.stage0(x) if rows is None else rows_ck(self.stage0, x, rows)
        e4 = self.stage1(e1) if rows is None else rows_ck(self.stage1, e1, rows)
        e16 = self.l2(self.d2(e4))
        e64 = self.l3(self.d3(e16))
        return e1, e4, e16, e64


class HVAE(nn.Module):
    def __init__(self, C, ctype=None, group=None, levels=None, cfg=None):
        super().__init__()
        cfg = dict(HVAE_DEFAULTS, **(cfg or {}))
        self.C = C = int(C)
        self.W = int(cfg["W"])
        assert self.W % 64 == 0, "W must be a multiple of 64"
        E, h1, h2, h3, h4, hd, hc = (int(cfg[k]) for k in ("emb", "h1", "h2", "h3", "h4", "hd", "hc"))
        self.zd = [int(cfg[k]) for k in LAYERS]
        self.ls_min, self.ls_max = float(cfg["ls_min"]), float(cfg["ls_max"])
        self.ckpt, self.ckpt_min_rows = bool(cfg["ckpt"]), int(cfg["ckpt_min_rows"])
        self.anchor, self.anchor_k = str(cfg["anchor"]) == "interp", int(cfg["anchor_k"])

        # ---- channel types / DISC levels -------------------------------------------------------------------------------
        ct = np.zeros(C, np.int64) if ctype is None else np.asarray(ctype, np.int64).copy()
        disc = []
        for c in range(C):
            if ct[c] == DISC:
                lv = None if levels is None else levels[c]
                if lv is None or len(np.unique(np.asarray(lv, float))) < 2:
                    ct[c] = CONT  # a DISC channel without >= 2 levels is decoded as CONT
                else:
                    disc.append(c)
        self.n_disc = len(disc)
        kmax = max([len(np.unique(np.asarray(levels[c], float))) for c in disc] or [1])
        lev = np.zeros((max(self.n_disc, 1), kmax))
        lmask = np.zeros((max(self.n_disc, 1), kmax), bool)
        self.disc_K = []
        for j, c in enumerate(disc):
            v = np.unique(np.asarray(levels[c], float))
            lev[j, : len(v)] = v
            lev[j, len(v) :] = v[-1]
            lmask[j, : len(v)] = True
            self.disc_K.append(len(v))
        dof = -np.ones(C, np.int64)
        dof[disc] = np.arange(self.n_disc)
        self.register_buffer("ctype_t", torch.as_tensor(ct))
        self.register_buffer("disc_of", torch.as_tensor(dof))
        self.register_buffer("disc_chan", torch.as_tensor(np.array(disc, np.int64)))
        self.register_buffer("lev", torch.as_tensor(lev, dtype=torch.float32))
        self.register_buffer("lev_mask", torch.as_tensor(lmask))

        # ---- bounds (BOUND channels) -----------------------------------------------------------------------------------
        lo = np.asarray(
            cfg.get("bound_lo") if cfg.get("bound_lo") is not None else np.full(C, -3.0), float
        ).copy()
        hi = np.asarray(
            cfg.get("bound_hi") if cfg.get("bound_hi") is not None else np.full(C, 3.0), float
        ).copy()
        bad = ~(np.isfinite(lo) & np.isfinite(hi) & (hi > lo))
        lo[bad], hi[bad] = -3.0, 3.0
        m = float(cfg["bound_margin"]) * (hi - lo)
        self.register_buffer("blo", torch.as_tensor(lo - m, dtype=torch.float32))
        self.register_buffer("bhi", torch.as_tensor(hi + m, dtype=torch.float32))

        # ---- groups ----------------------------------------------------------------------------------------------------
        g = np.zeros(C, np.int64) if group is None else np.asarray(group, np.int64)
        iso_in = np.zeros(C, bool) if cfg.get("isolated") is None else np.asarray(cfg["isolated"], bool)
        ids = [k for k in np.unique(g[~iso_in]) if np.sum((g == k) & ~iso_in) >= 2]
        Mg = np.zeros((len(ids), C), np.float32)
        for i, k in enumerate(ids):
            Mg[i, (g == k) & ~iso_in] = 1.0
        self.G = len(ids)
        iso = Mg.sum(0) == 0
        self.register_buffer("Mg", torch.as_tensor(Mg))
        self.register_buffer("iso", torch.as_tensor(iso.astype(np.float32)))
        self.register_buffer("gsize", torch.as_tensor(np.maximum(Mg.sum(1), 1.0)))
        self.cfg = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in cfg.items()}
        self.init_args = dict(
            C=C,
            ctype=ct.tolist(),
            group=g.tolist(),
            levels=[
                None if (levels is None or levels[c] is None) else np.asarray(levels[c], float).tolist()
                for c in range(C)
            ],
        )

        # ---- modules ---------------------------------------------------------------------------------------------------
        z64, z16, z4, z1 = self.zd
        self.emb = nn.Embedding(C, E)
        nn.init.normal_(self.emb.weight, std=0.5)
        self.enc = Encoder(3 + E, h1, h2, h3, h4)
        self.q64 = _head(h4 + 1, hd, 2 * z64)
        self.pz64 = nn.Conv1d(z64, hd, 1)
        self.rb64 = ResBlock(hd)
        if self.G > 0:
            self.gproj = nn.Linear(E, hd)
            self.rb16a, self.rb16b = ResBlock(hd), ResBlock(hd)
            self.p16 = _conv(hd, 2 * z16, 3)
            self.q16 = _head(hd + h3 + 1, hd, 2 * z16)
            self.pz16 = nn.Conv1d(z16, hd, 1)
            self.rb4a, self.rb4b = ResBlock(hd), ResBlock(hd)
            self.p4 = _conv(hd, 2 * z4, 3)
            self.q4 = _head(hd + h2 + 1, hd, 2 * z4)
            self.pz4 = nn.Conv1d(z4, hd, 1)
        for p in [self.p16, self.p4] if self.G > 0 else []:
            nn.init.zeros_(p.weight)
            nn.init.zeros_(p.bias)
        self.c4proj = nn.Conv1d(hd, hc, 1)
        self.cproj = nn.Linear(E, hc)
        self.rb1 = ResBlock(hc)
        self.p1 = _conv(hc, 2 * z1, 3)
        nn.init.zeros_(self.p1.weight)
        nn.init.zeros_(self.p1.bias)
        self.e4p, self.e16p, self.e64p = nn.Conv1d(h2, hc, 1), nn.Conv1d(h3, hc, 1), nn.Conv1d(h4, hc, 1)
        self.q1 = _head(hc + h1 + hc + 1, hc, 2 * z1)
        self.pz1 = nn.Conv1d(z1, hc, 1)
        self.hproj = nn.Linear(E, hc)
        self.head = ResBlock(hc)  # 3 dilated residual layers (1, 2, 4)
        self.out = nn.Conv1d(hc, 1, 1)
        if self.n_disc:
            self.Wd = nn.Parameter(torch.randn(self.n_disc, hc, kmax) / np.sqrt(hc))
            self.bd = nn.Parameter(torch.zeros(self.n_disc, kmax))

    # ------------------------------------------------------------------------------------------------------------------
    def n_params(self):
        return int(sum(p.numel() for p in self.parameters()))

    def _ls(self, ls):
        return ls.clamp(self.ls_min, self.ls_max)

    def _gmean(self, e, v):
        """group masked mean. e (B,C,h,L), v (B,C,L) visible fractions -> (B*G,h,L) features, (B*G,1,L) group vis"""
        B, _, h, L = e.shape
        num = torch.einsum("gc,bchl->bghl", self.Mg.to(e.dtype), e * v[:, :, None])
        den = torch.einsum("gc,bcl->bgl", self.Mg.to(e.dtype), v)
        f = num / (den[:, :, None] + 1e-6)
        gv = den / self.gsize.to(e.dtype)[None, :, None]
        return f.reshape(B * self.G, h, L), gv.reshape(B * self.G, 1, L)

    def _gauss_res(self, prior_net, post_net, s, feat, sample):
        mu_p, ls_p = prior_net(s).chunk(2, 1)
        ls_p = self._ls(ls_p)
        dmu, dls = post_net(torch.cat([s, feat], 1)).chunk(2, 1)
        dls = dls.clamp(self.ls_min, self.ls_max)
        mu_q, ls_q = mu_p + dmu, ls_p + dls
        z = mu_q + torch.exp(ls_q) * torch.randn_like(mu_q) if sample else mu_q
        return z, kl_res(dmu, dls, ls_p)

    def nearest_level(self, x):
        """x (B,W,C) -> (B,W,n_disc) index of the nearest level of every DISC channel"""
        xd = x.index_select(2, self.disc_chan)
        d = (xd[..., None] - self.lev.to(x.dtype)[None, None]).abs()
        d = d.masked_fill(~self.lev_mask[None, None], float("inf"))
        return d.argmin(-1)

    def _chan(self, sel_c, c4, e1s, e4s, e16s, e64s, v1s, xc, vc, eps):
        """channel-level decoder for a chunk of channels sel_c (Cc,): c4 (B,Cc,hd,L4) stride-4 state, e*s (B,Cc,h,L)
        the channels' encoder features, v1s/xc/vc (B,Cc,W) visibility / visible input / vis mask, eps (B,Cc,z1,W) or
        None (posterior mean). -> mean (B,Cc,W), kl1 (B,Cc,z1,W), DISC logits (B,n_d in chunk,W,Kmax)"""
        B, Cc, hd, L4 = c4.shape
        W = e1s.shape[-1]
        dt = c4.dtype
        N = B * Cc
        ems = self.emb.weight.to(dt).index_select(0, sel_c)
        t4 = self.c4proj(c4.reshape(N, hd, L4)) + self.cproj(ems).repeat(B, 1)[:, :, None]
        s1 = self.rb1(up(t4, 4))  # (N,hc,W)
        coarse = (
            up(self.e4p(e4s.reshape(N, -1, L4)), 4)
            + up(self.e16p(e16s.reshape(N, -1, e16s.shape[-1])), 16)
            + up(self.e64p(e64s.reshape(N, -1, e64s.shape[-1])), 64)
        )
        mu_p, ls_p = self.p1(s1).chunk(2, 1)
        ls_p = self._ls(ls_p)
        dmu, dls = self.q1(
            torch.cat([s1, e1s.reshape(N, -1, W), coarse, v1s.reshape(N, 1, W)], 1)
        ).chunk(2, 1)
        dls = self._ls(dls)
        z = mu_p + dmu
        if eps is not None:
            z = z + torch.exp(ls_p + dls) * eps.reshape(N, -1, W)
        kl1 = kl_res(dmu, dls, ls_p).view(B, Cc, -1, W)
        hfeat = self.head(s1 + self.pz1(z) + self.hproj(ems).repeat(B, 1)[:, :, None])
        hc = hfeat.shape[1]
        raw = self.out(F.gelu(hfeat)).view(B, Cc, W)
        ct = self.ctype_t.index_select(0, sel_c)
        lo = self.blo.to(dt).index_select(0, sel_c)[None, :, None]
        hi = self.bhi.to(dt).index_select(0, sel_c)[None, :, None]
        mean = raw
        if bool((ct == BOUND).any()):
            mean = torch.where((ct == BOUND)[None, :, None], lo + (hi - lo) * torch.sigmoid(raw), mean)
        if bool((ct == COUNT).any()):
            S = torch.cumsum(F.softplus(raw), -1)
            if not self.anchor:
                a = torch.nanmedian(
                    torch.where(vc, xc - S.detach(), torch.full_like(xc, float("nan"))), -1
                ).values
                S = torch.nan_to_num(a, nan=0.0)[..., None] + S
            mean = torch.where((ct == COUNT)[None, :, None], S, mean)
        if self.anchor and bool((ct != DISC).any()):
            e = torch.where(vc, xc - mean, torch.zeros_like(mean))
            d = visible_anchor(e.reshape(N, W), vc.reshape(N, W), self.anchor_k).view(B, Cc, W)
            mean = torch.where((ct != DISC)[None, :, None], mean + d, mean)
            if bool((ct == BOUND).any()):
                mean = torch.where(
                    (ct == BOUND)[None, :, None], torch.minimum(torch.maximum(mean, lo), hi), mean
                )
        lt = c4.new_zeros(B, 0, W, self.lev.shape[1])
        if self.n_disc:
            dof = self.disc_of.index_select(0, sel_c)
            dpos = torch.nonzero(dof >= 0).reshape(-1)
            if dpos.numel():
                did = dof.index_select(0, dpos)
                hf = F.gelu(hfeat.view(B, Cc, hc, W).index_select(1, dpos))  # (B,nd,hc,W)
                lt = (
                    torch.einsum("bdhw,dhk->bdwk", hf, self.Wd.to(dt).index_select(0, did))
                    + self.bd.to(dt).index_select(0, did)[None, :, None, :]
                )
                lt = lt.masked_fill(~self.lev_mask.index_select(0, did)[None, :, None, :], -1e9)
                dm = (
                    torch.softmax(lt, -1) * self.lev.to(dt).index_select(0, did)[None, :, None, :]
                ).sum(-1)
                full = torch.zeros_like(mean).index_copy(1, dpos, dm)
                isd = torch.zeros(Cc, dtype=torch.bool, device=dev_of(mean)).index_fill(0, dpos, True)
                mean = torch.where(isd[None, :, None], full, mean)
        return mean, kl1, lt

    # ------------------------------------------------------------------------------------------------------------------
    def forward(self, x, vis, noise=None, chan_sel=None, sample=None):
        """x (B,W,C) scaled (any value where not visible, NaN allowed), vis (B,W,C) bool (True = visible to the encoder);
        noise (B,W,C) optional, added to the encoder input only. chan_sel: optional 1-D index of channels for which the
        channel-level decoder is run (evaluation speed-up; outputs then cover these channels only, in this order).
        Returns dict(mean (B,W,Cs), disc_logits (list of (B,W,K_c) per DISC channel in output order, or None),
        disc_logits_t (B,n_d,W,Kmax) padded, disc_pos (output positions of DISC channels), kl (4 per-layer KL, summed over
        dims/positions/units, mean over batch), kl_dims (4 tensors (D_l,): mean KL per latent element of each dim),
        kl_n (4 ints: latent elements per dim per window))."""
        B, W, C = x.shape
        assert C == self.C and W % 64 == 0
        sample = self.training if sample is None else sample
        dt = x.dtype
        dev = x.device
        vis = vis.bool()
        visf = vis.to(dt)
        xi = x if noise is None else x + noise
        xv = torch.where(vis, xi, torch.zeros((), dtype=dt, device=dev))
        dv = torch.cat(
            [torch.zeros_like(xv[:, :1]), (xv[:, 1:] - xv[:, :-1]) * (visf[:, 1:] * visf[:, :-1])], 1
        )
        inp = torch.stack([xv, dv, visf], -1).permute(0, 2, 3, 1)  # (B,C,3,W)
        em = self.emb.weight.to(dt)
        inp = torch.cat([inp, em[None, :, :, None].expand(B, C, em.shape[1], W)], 2).reshape(
            B * C, -1, W
        )
        ck = self.ckpt and self.training and torch.is_grad_enabled() and B * C * W >= self.ckpt_min_rows
        e1, e4, e16, e64 = self.enc(inp, max(1, self.ckpt_min_rows // W) if ck else None)
        v1 = visf.permute(0, 2, 1)  # (B,C,W)
        v4, v16, v64 = F.avg_pool1d(v1, 4), F.avg_pool1d(v1, 16), F.avg_pool1d(v1, 64)
        L4, L16, L64 = W // 4, W // 16, W // 64

        # ---- z64 (global) ----
        e64b = e64.view(B, C, -1, L64)
        den = v64.sum(1, keepdim=True)
        g64 = (e64b * v64[:, :, None]).sum(1) / (den + 1e-6)
        mu, ls = self.q64(torch.cat([g64, den / C], 1)).chunk(2, 1)
        ls = self._ls(ls)
        z64 = mu + torch.exp(ls) * torch.randn_like(mu) if sample else mu
        kls = [kl_std(mu, ls).view(B, 1, self.zd[0], L64)]
        d64 = self.rb64(self.pz64(z64))  # (B,hd,L64)
        hd = d64.shape[1]

        # ---- z16, z4 (groups) ----
        if self.G > 0:
            G = self.G
            gemb = self.gproj((self.Mg.to(dt) @ em) / self.gsize.to(dt)[:, None])  # (G,hd)
            s = (up(d64, 4)[:, None] + gemb[None, :, :, None]).reshape(B * G, hd, L16)
            s = self.rb16a(s)
            f, gv = self._gmean(e16.view(B, C, -1, L16), v16)
            z, kl = self._gauss_res(self.p16, self.q16, s, torch.cat([f, gv], 1), sample)
            kls.append(kl.view(B, G, self.zd[1], L16))
            s = self.rb16b(s + self.pz16(z))
            s = self.rb4a(up(s, 4))
            f, gv = self._gmean(e4.view(B, C, -1, L4), v4)
            z, kl = self._gauss_res(self.p4, self.q4, s, torch.cat([f, gv], 1), sample)
            kls.append(kl.view(B, G, self.zd[2], L4))
            s4 = self.rb4b(s + self.pz4(z)).view(B, G, hd, L4)
        else:
            kls += [x.new_zeros(B, 0, self.zd[1], L16), x.new_zeros(B, 0, self.zd[2], L4)]

        # ---- channel level (per-channel independent: run in checkpointed channel chunks when training is large) ----
        if chan_sel is None:
            sel_t = torch.arange(C, device=dev)
        else:
            sel_t = torch.as_tensor(chan_sel, dtype=torch.long, device=dev).reshape(-1)
        Cs = int(sel_t.numel())

        def pick(t):  # t (B,C,...) -> (B,Cs,...)
            return t if chan_sel is None else t.index_select(1, sel_t)

        c4 = self.iso.to(dt).index_select(0, sel_t)[None, :, None, None] * up(d64, 16)[:, None]
        if self.G > 0:
            c4 = c4 + torch.einsum("gc,bghl->bchl", self.Mg.to(dt).index_select(1, sel_t), s4)
        e1v, e4v = pick(e1.view(B, C, -1, W)), pick(e4.view(B, C, -1, L4))
        e16v, e64v = pick(e16.view(B, C, -1, L16)), pick(e64.view(B, C, -1, L64))
        xc, vc = pick(xv.permute(0, 2, 1)), pick(vis.permute(0, 2, 1))
        v1s = pick(v1)
        eps = torch.randn(B, Cs, self.zd[3], W, dtype=dt, device=dev) if sample else None
        cc = max(1, self.ckpt_min_rows // (B * W)) if ck else Cs
        outs = []
        for a0 in range(0, Cs, cc):
            sl = slice(a0, a0 + cc)
            args = (
                sel_t[sl],
                c4[:, sl],
                e1v[:, sl],
                e4v[:, sl],
                e16v[:, sl],
                e64v[:, sl],
                v1s[:, sl],
                xc[:, sl],
                vc[:, sl],
                None if eps is None else eps[:, sl],
            )
            outs.append(checkpoint(self._chan, *args, use_reentrant=False) if ck else self._chan(*args))
        mean = outs[0][0] if len(outs) == 1 else torch.cat([o[0] for o in outs], 1)
        kls.append(outs[0][1] if len(outs) == 1 else torch.cat([o[1] for o in outs], 1))
        lt = outs[0][2] if len(outs) == 1 else torch.cat([o[2] for o in outs], 1)
        disc_logits = None
        dpos = torch.zeros(0, dtype=torch.long, device=dev)
        if self.n_disc:
            dof = self.disc_of.index_select(0, sel_t)
            dpos = torch.nonzero(dof >= 0).reshape(-1)
            if dpos.numel():
                did = dof.index_select(0, dpos).tolist()
                disc_logits = [lt[:, j, :, : self.disc_K[d]] for j, d in enumerate(did)]
        if lt.shape[1] == 0:
            lt = None

        kl_sum = [k.sum((1, 2, 3)).mean() for k in kls]
        kl_dims = [k.mean((0, 1, 3)) if k.shape[1] > 0 else k.new_zeros(k.shape[2]) for k in kls]
        kl_n = [int(k.shape[1] * k.shape[3]) for k in kls]
        return dict(
            mean=mean.permute(0, 2, 1),
            disc_logits=disc_logits,
            disc_logits_t=lt,
            disc_pos=dpos,
            kl=kl_sum,
            kl_dims=kl_dims,
            kl_n=kl_n,
        )


def build_from_state(state_dict, init_args, cfg):
    """rebuild an HVAE from (state_dict, model.init_args, model.cfg) -- no ctx needed"""
    m = HVAE(init_args["C"], init_args["ctype"], init_args["group"], init_args["levels"], cfg)
    m.load_state_dict(state_dict)
    return m
