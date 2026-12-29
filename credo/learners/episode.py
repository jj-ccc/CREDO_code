"""A variational local model of right-skewed intermittent observations.

Forecast relative to the quiet operating point. Peers, activity over several
scales and the low state are available, never a quantization grid.
"""

import torch
from torch import nn
from torch.nn import functional as F
from credo.learners import masked as mv


class Episode(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(32, width, 1),
            *[mv.Block(width, d) for d in (1, 2, 4, 8, 16, 32, 64, 1, 3, 12)],
            nn.Conv1d(width, 48, 1),
        )
        self.dec = nn.Sequential(
            nn.Conv1d(24, width, 1),
            mv.Block(width, 1),
            mv.Block(width, 6),
            nn.Conv1d(width, 13, 1),
        )

    def forward(self, x, ref, fast, step, obs):
        def avg(y, k):
            return F.avg_pool1d(y[:, None], k, 1, k // 2, count_include_pad=False)[:, 0]

        a = x - torch.roll(x, 1, 1)
        b = x - torch.roll(x, -1, 1)
        groups = [
            x,
            x / step,
            ref,
            fast,
            a / step,
            b / step,
            step.log().expand_as(x),
            obs,
        ]
        votes = []
        for k in (7, 25, 73, 189):
            mu = avg(x, k)
            std = (avg(x * x, k) - mu * mu).clip(0.0001, 1.0e4).sqrt()
            q = avg(torch.exp(-abs(x) * 4), k)
            amp = avg(torch.minimum(abs(a), step * 5), k)
            groups.extend([mu, x - mu, std, amp / step, q * 3, avg(ref, k)])
            votes.append(mu)
        z = torch.stack(groups, 1)
        h, lv = self.enc(torch.asinh(z).clamp(-5.0, 5.0)).chunk(2, 1)
        kl = 0.0
        if self.training:
            lv = lv.float().clamp(-9.0, 2.0)
            kl = 0.5 * (h.float().square() + lv.exp() - lv - 1.0).mean()
            h = h + torch.randn_like(h) * torch.exp(0.5 * lv)
        out = self.dec(h).float()
        y = (torch.stack(votes, 1) * out[:, 1:5].softmax(1)).sum(1) + out[:, 0] * step.clamp_min(0.2)
        score = out[:, 5:]
        return (y - x) * (1.0 - score.softmax(1)[:, 0]), score, kl
