"""Local innovation gain test for short stochastic noise intervals."""

import numpy as np
from scipy.ndimage import uniform_filter1d, gaussian_filter1d
from credo.proposals.repair import runs, med


def avg(x, n):
    return uniform_filter1d(x, n, axis=0, mode="reflect")


def features(ev, width):
    x = ev.x
    observed = np.isfinite(x)
    z = np.where(observed, (x - ev.m) / ev.s, 0.0)
    d = np.diff(z, axis=0, prepend=z[:1])
    ok = observed & np.roll(observed, 1, axis=0)
    dx = np.where(ok, abs(d), np.nan)
    sd = np.maximum(0.045, np.nanquantile(dx, 0.65, axis=0))
    v = abs(d) / sd
    size = avg(np.minimum(v, 3.5), width)
    medium = avg(np.minimum(v, 3.5), width * 9)
    bg = med(size)
    baseline = np.maximum(0.28, 0.45 * bg + 0.55 * np.clip(medium, 0.55 * bg, 1.6 * bg))
    # Estimate local variance inflation relative to comparable flanks.
    score = size / baseline
    flips = avg((d * np.roll(d, 1, axis=0) < 0).astype(float), width)
    closed = avg(ok.astype(float), width) > 0.98
    present = avg((v > 0.18).astype(float), width)
    activity = np.mean((score > 1.5) & (flips > 0.53) & closed, axis=1)
    # The contrast between a mean trajectory and the raw signal is a proxy
    # for intrinsic roughness. Preserve genuine level shifts.
    return z, score, flips, closed, present, activity, sd


def denoise(
    ev,
    y,
    flags,
    masked,
    width=19,
    ratio=1.8,
    turn=0.52,
    min_active=0.0,
    mix=0.6,
    scale=1.0,
    method="local",
    window=1.55,
    density=0.001,
    tail=5.0,
    cohort=0.55,
    minimum=0.04,
):
    if not hasattr(ev, "noise_feats"):
        ev.noise_feats = {}
    if width not in ev.noise_feats:
        ev.noise_feats[width] = features(ev, width)
    z, score, flips, closed, present, activity, sd = ev.noise_feats[width]
    if np.quantile(sd, 0.75) < minimum:
        return 0
    hit = (
        (score >= ratio)
        & (flips >= turn)
        & closed
        & (present >= min_active)
        & (activity[:, None] < cohort)
    )
    if np.mean(hit) < density:
        return 0
    smooth = gaussian_filter1d(z, window, axis=0)
    cloud = (ev.gl - ev.m) / ev.s
    if method == "point":
        cloud = (masked["point"] - ev.m) / ev.s
    if method == "flat":
        cloud = (masked["block"] - ev.m) / ev.s
    target = (1 - mix) * smooth + mix * cloud
    step = (target - z) * np.clip(scale * (1 - 1 / np.maximum(score, 1.0) ** 2), 0.2, 1)
    changed = (ev.x != y) & np.isfinite(ev.x)
    n = 0
    for c in range(z.shape[1]):
        for l, h in runs(hit[:, c]):
            if h - l < max(3, width // 4):
                continue
            d = step[l:h, c]
            if np.mean(abs(d)) < 0.20:
                continue
            if abs(np.sum(d)) > 0.42 * np.sum(abs(d)):
                continue
            if np.max(abs(d)) > tail * np.mean(abs(d)):
                continue
            rows = np.arange(l, h)
            update = ~changed[l:h, c]
            y[rows[update], c] = ev.x[rows[update], c] + ev.s[c] * d[update]
            flags[rows[update], c] = True
            n += int(update.sum())
    return n


def widespread(ev):
    if not hasattr(ev, "jitter_support"):
        z, score, flips, closed, present, activity, sd = features(ev, 25)
        hit = (score > 1.85) & (flips > 0.54) & (present > 0.75) & closed
        strength = np.mean(hit, axis=0) / np.maximum(0.05, closed.mean(0))
        # Demand recurrent episodes across channels, not a single excited sensor.
        ev.jitter_support = np.median(strength) > 0.016 and np.percentile(strength, 25) > 0.008
    return ev.jitter_support
