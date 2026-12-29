"""Industrial processes with sustained levels, plant-wide switches and rare local bursts."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from credo.proposals.repair import med, runs


def industrial(ev):
    x = ev.x
    if np.mean(ev.stair) < 0.55:
        return False
    step = med(abs(np.diff(x, axis=0))) / ev.s
    return np.quantile(step, 0.75) < 0.01


def features(ev, p):
    if hasattr(ev, "plant"):
        return ev.plant
    z = (ev.x - ev.m) / ev.s
    g = (ev.gb - ev.m) / ev.s
    l = (ev.gl - ev.m) / ev.s
    ensemble = (0.5 * (p["block"] + p["long"]) - ev.m) / ev.s
    extreme = np.sum(abs(z) > 5, axis=1)
    count = np.isfinite(z).sum(1)
    share = extreme / np.maximum(count, 1)
    ev.plant = z, g, l, ensemble, share
    return ev.plant


def operate(
    ev,
    y,
    f,
    p,
    peak=10.0,
    core=5.0,
    cohort=0.34,
    side=4.0,
    duration=110,
    dyn=0.06,
    mixture=0.88,
    protect=True,
    burst=True,
    restore=0.7,
):
    if not industrial(ev):
        return 0
    z, g, l, ensemble, share = features(ev, p)
    operations = [0, 0]
    sync = uniform_filter1d((share >= cohort).astype(float), 31) > 0.45
    for c in range(z.shape[1]):
        v = z[:, c]
        far = abs(v) > core
        group = uniform_filter1d(far.astype(float), 13) > 0.16
        for a, b in runs(group):
            if b - a < 12:
                continue
            j = np.arange(a, b)[far[a:b]]
            if len(j) < 5:
                continue
            jj = np.arange(a, b)[np.isfinite(v[a:b])]
            if np.mean(sync[j]) > 0.35:
                if protect and b - a > 45:
                    # A coordinated extreme is a valid operating state. Reject
                    # proposed collapses into the ordinary range, allowing
                    # repairs supported by the visible local level.
                    old = (y[j, c] - ev.m[c]) / ev.s[c]
                    moving = abs(v[j] - old) > restore * abs(v[j])
                    stable = med(abs(np.diff(v[j]))) < 0.12 or med(abs(v[j] - l[j, c])) < 0.25 * med(
                        abs(v[j])
                    )
                    if stable:
                        keep = j[moving & sync[j]]
                        y[keep, c] = ev.x[keep, c]
                        f[keep, c] = False
                        operations[0] += len(keep)
                continue
            if not burst or b - a > duration or a < 10 or b + 10 > len(y):
                continue
            if np.max(abs(v[j])) < peak:
                continue
            flank = np.r_[v[a - 16 if a >= 16 else 0 : a], v[b : b + 16]]
            if np.isfinite(flank).sum() < 15 or np.nanpercentile(abs(flank), 80) > side:
                continue
            if med(abs(np.diff(v[j]))) < dyn:
                continue
            if med(abs(ensemble[j, c])) > min(side, 0.45 * med(abs(v[j]))):
                continue
            if med(abs(g[j, c] - v[j])) < 0.40 * med(abs(v[j])):
                continue
            # Both VAE block predictions have evidence for an ordinary level.
            # Keep any earlier correction that has already eliminated the excursion.
            left = med(v[max(0, a - 16) : a])
            right = med(v[b : b + 16])
            if not np.isfinite(left + right):
                continue
            idx = jj[abs((y[jj, c] - ev.m[c]) / ev.s[c]) > core * 0.65]
            if not len(idx):
                continue
            bridge = left + (right - left) * (idx - a + 1) / (b - a + 1)
            pred = 0.82 * ensemble[idx, c] + 0.18 * g[idx, c]
            target = mixture * pred + (1 - mixture) * bridge
            if np.mean(abs(v[idx] - target)) < 0.20:
                continue
            y[idx, c] = ev.m[c] + ev.s[c] * target
            f[idx, c] = True
            operations[1] += len(idx)
    return operations


def quiet_review(
    ev,
    y,
    f,
    masked,
    info,
    short,
    weak=0.002,
    rate=0.008,
    threshold=0.55,
    cut=2.0,
    guard=True,
    add=False,
    admit=False,
    soft=False,
    flat=False,
):
    """Require a second view before changing a quiet, coordinated process."""
    x = ev.x
    if info["support"] >= weak or np.mean(abs(np.diff(x, axis=0) / ev.s) > 1.0) >= rate:
        return 0
    valid = np.isfinite(x)
    active = valid & (y != x)
    d = np.where(active, (y - x) / ev.s, 0.0)

    def vote(pred):
        return np.where(active, (pred - x) * d / ev.s / np.maximum(d * d, 0.01), 0.0).clip(-1.0, 1.0)

    anchor = vote(ev.gl)
    nearest = vote(masked["point"])
    bulk = vote(ev.gb)
    deep = vote(masked["block"])
    support = 0.50 * anchor + 0.25 * nearest + 0.15 * bulk + 0.10 * deep
    if guard:
        support = np.minimum(support, 0.65 * anchor + 0.35 * bulk)
    keep = (support >= threshold) & (abs(d) <= cut)
    if soft:
        alpha = (support / threshold).clip(0.0, 1.0)
        update = active & ~keep & (abs(d) <= cut) & (alpha * abs(d) >= 0.2)
        y[update] = x[update] + alpha[update] * (y[update] - x[update])
        keep |= update
    drop = active & ~keep
    y[drop] = x[drop]
    f[drop] = False
    new = np.zeros_like(active)
    if add or admit:
        prob, kind, delta, obs, conf = short.posterior
        sel = obs & (prob >= 0.8) & (abs(delta) > 0.27) & ((kind == 2) | (kind == 3) | (kind == 4))
        sel &= (ev.gb - x) * delta / ev.s > 0.6 * delta**2
        sel &= (masked["block"] - x) * delta / ev.s > 0.4 * delta**2
        if not admit:
            sel &= (ev.gl - x) * delta / ev.s > 0.45 * delta**2
        new = sel & ~(active & keep)
        y[new] = x[new] + 0.7 * (delta * ev.s)[new]
        f[new] = True
    return [int(drop.sum()), int(new.sum())]
