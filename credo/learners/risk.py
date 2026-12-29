"""Review the expected benefit of a new posterior edit missing from the old VAE track."""

import numpy as np
from . import consensus


def support(ev, y, base, masked, net):
    x = ev.x
    active = np.isfinite(x) & (y != x) & (base == x)
    idx = np.where(active)
    c = idx[1]
    if not len(c):
        return None
    v = x[idx]
    d = y[idx] - v

    def agree(q):
        return ((q[idx] - v) * d / np.maximum(d * d, (0.05 * ev.s[c]) ** 2)).clip(-1.0, 1.0)

    prior = agree(ev.gb)
    hide = 0.5 * agree(masked["block"]) + 0.5 * agree(masked["long"])
    local = 0.5 * agree(ev.gl) + 0.5 * agree(masked["point"])
    ts, vlm = consensus.judges(ev)
    peers = 0.20 * (ts[idx] < 0.10) + 0.30 * vlm[idx]
    conf = net["prob"][idx][:, 1:].max(axis=1)
    magnitude = abs(d) / ev.s[c]
    view = 0.35 * prior + 0.45 * hide + 0.20 * local + peers
    return idx, d, magnitude, view, prior, hide, local, conf, peers


def check(
    ev,
    y,
    f,
    inputs,
    threshold=0.20,
    scale=0.30,
    conf=0.5,
    lower=0.2,
    minview=-2.0,
    marginal=0.0,
    prior=0.0,
    raw=0.0,
    tail=4.0,
):
    if inputs is None:
        return 0
    idx, d, amount, view, legacy, hidden, local, p, peers = inputs
    x = ev.x
    vote = view + conf * (p - 0.65) + raw * (p - 0.95) + prior * (legacy - hidden)
    alpha = np.clip(1.0 + (vote - threshold) / scale, 0.0, 1.0)
    change = (amount < tail) & (
        (vote < threshold) | (amount < lower) | (np.maximum(legacy, hidden) < minview)
    )
    revoke = change & (
        (alpha * amount < 0.20) | (amount < lower) | (np.maximum(legacy, hidden) < minview)
    )
    if marginal:
        revoke |= change & (amount < marginal) & (vote < threshold)
    rows = tuple(j[change] for j in idx)
    drop = tuple(j[revoke] for j in idx)
    y[rows] = x[rows] + alpha[change] * d[change]
    y[drop] = x[drop]
    f[drop] = False
    return [int(change.sum()), int(revoke.sum())]
