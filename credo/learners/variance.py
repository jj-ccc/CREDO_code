"""Write a noise estimate only on sustained, sufficiently strong noisy intervals."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from credo.proposals.repair import runs


def project(
    ev,
    y,
    f,
    net,
    prob=0.70,
    alpha=0.84,
    smooth=7,
    minimum=5,
    mode="both",
    cutoff=0.20,
    agreement=0.0,
    adaptive=False,
):
    p = net["prob"]
    d = net["delta"]
    ok = np.isfinite(ev.x)
    sm = uniform_filter1d(p, smooth, axis=0)
    u = np.where(ok, (y - ev.x) / ev.s, 0.0)
    sel = (sm >= prob) & ok
    if mode == "miss":
        sel &= u == 0
    if mode == "old":
        sel &= u != 0
    if agreement:
        consistency = (ev.gl - ev.x) * d
        sel &= consistency >= agreement * d**2 * ev.s
    w = np.clip(sm * alpha, 0.20, 1.0) if adaptive else alpha
    target = u + w * (d - u)
    changed = 0
    for c in range(p.shape[1]):
        for a, b in runs(sel[:, c]):
            if b - a < minimum:
                continue
            step = target[a:b, c]
            if np.mean(abs(step)) < cutoff:
                continue
            y[a:b, c] = ev.x[a:b, c] + ev.s[c] * step
            f[a:b, c] = step != 0.0
            changed += b - a
    return int(changed)
