"""Aggregating hypotheses for the local clock."""

import numpy as np, json


def read(folder):
    cfg = json.loads((folder / "done.json").read_text())
    t, c = cfg["shape"]
    k = np.array(cfg["offsets"])
    block = cfg["block"]
    num = (t + block - 1) // block
    for a in range(0, c, 3):
        m = min(c - a, 3)
        data = np.empty((m, num, len(k), block), np.uint8)
        for fold in (0, 1):
            group = np.arange(num) * block // 4096 % 2
            data[:, group == fold] = np.load(folder / f"fold{fold}_channels{a}.npy")
        for j in range(m):
            q = np.ascontiguousarray(data[j].transpose(0, 2, 1)).reshape(-1, len(k))
            yield j + a, k, q[:t].astype("f") / 255.0


def proposed(x, k, q, orientation):
    n = len(x)
    loc = np.arange(n)
    where = loc[:, None] + k[None]
    raw = x[where.clip(0, n - 1)]
    valid = (where >= 0) & (where < n) & np.isfinite(raw) & np.isfinite(x[:, None])
    odds = (q / (1.002 - q)) * np.clip(1.0 + 0.92 * orientation * np.sign(k), 0.06, 1.94)
    odds = np.where(valid, odds, 0.0)
    choice = odds.argmax(1)
    peak = odds[loc, choice]
    lag = k[choice]
    return np.nan_to_num(raw[loc, choice] - x), lag, peak


def adjust(u, step, q, lag, limit=0.2, bias=2.0, start=0.2):
    weight = q / (q + bias)
    active = (weight >= start) & (abs(u) > 0.01 * step)
    if not active.any():
        return u * 0.0, active
    # Group only consecutive points that favor the same shift. Remove tiny proposals.
    episode = np.where(active, lag, 0)
    changes = np.r_[0, np.flatnonzero(np.diff(episode)) + 1]
    size = np.diff(np.r_[changes, len(episode)])
    scale = np.add.reduceat(abs(u * weight), changes) / size
    active &= np.repeat(scale >= limit * step, size)
    return np.where(active, weight * u, 0.0), active
