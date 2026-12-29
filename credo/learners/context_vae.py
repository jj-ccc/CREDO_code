"""Conditional denoiser for changes in the local dependence structure.

A displacement is plausible when the centered trace disagrees with a peer
projection at several resolutions. Learn the sign and support of a reversion
without looking for another copy of the segment in the time series.
"""

import torch
from torch import nn
from torch.nn import functional as F
from credo.learners import masked as mv


class Context(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(32, width, 1),
            *[mv.Block(width, r) for r in (1, 2, 4, 8, 16, 32, 64, 1, 4)],
            nn.Conv1d(width, 64, 1),
        )
        self.decode = nn.Sequential(
            nn.Conv1d(32, width, 1),
            mv.Block(width, 1),
            mv.Block(width, 4),
            mv.Block(width, 1),
            nn.Conv1d(width, 14, 1),
        )

    def forward(self, x, ref, fast, step, obs):
        def avg(y, k):
            return F.avg_pool1d(y[:, None], k, 1, k // 2, count_include_pad=False)[:, 0]

        dx = torch.diff(x, prepend=x[:, :1], dim=1)
        dp = torch.diff(ref, prepend=ref[:, :1], dim=1)
        immediate = x - avg(x, 33)
        components = [
            x,
            ref,
            x - ref,
            dx / step,
            dp / step,
            immediate / step,
            fast / step,
            (immediate - fast) / step,
            step.log().expand_as(x),
            obs,
        ]
        fine = torch.tanh(dx / step)
        support = torch.tanh(dp / step)
        for span in (5, 15, 41, 95):
            u = x - avg(x, span)
            w = ref - avg(ref, span)
            components.extend(
                [
                    u / step,
                    w / step,
                    (u - w) / step,
                    avg(fine * support, span),
                    avg(fine.abs(), span),
                ]
            )
        components.extend([avg(x - ref, 45), avg(x - ref, 121)])
        inputs = torch.asinh(torch.stack(components, 1)).clamp(-4, 4)
        h, lv = self.encoder(inputs).chunk(2, 1)
        kl = 0.0
        if self.training:
            lv = lv.float().clamp(-9.0, 2.0)
            kl = 0.5 * (lv.exp() + h.float().square() - 1.0 - lv).mean()
            h = h + torch.randn_like(h) * torch.exp(0.5 * lv)
        out = self.decode(h).float()
        logit = out[:, 6:]
        votes = torch.stack([ref - x, fast - immediate, avg(x, 21) - x, avg(x, 89) - x], 1)
        proposal = (votes * torch.sigmoid(out[:, 1:5] - 1.6)).sum(1) + out[:, 0]
        return proposal * torch.sigmoid(out[:, 5]), logit, kl
