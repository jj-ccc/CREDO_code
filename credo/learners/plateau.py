"""Recover asynchronous plateaus on active channels with independently masked forecasts."""

import numpy as np
from credo.proposals.repair import med, runs
from scipy.ndimage import uniform_filter1d


def censored_mean(x, hide, k):
    obs = np.isfinite(x) & ~hide
    count = uniform_filter1d(obs.astype(float), k, axis=0, mode="nearest")
    total = uniform_filter1d(np.where(obs, x, 0.0), k, axis=0, mode="nearest")
    return total / np.maximum(count, 1.0e-10), count


def candidates(ev, span=10):
    x = ev.x
    same = np.vstack([np.zeros(x.shape[1], bool), np.diff(x, axis=0) == 0])
    common = (same.sum(1) >= max(3, x.shape[1] * 0.55)).astype(float)
    # Censor long runs when estimating the frequency of short natural plateaus.
    flat = np.zeros_like(same)
    spans = []
    for c in range(x.shape[1]):
        events = []
        for a, b in runs(same[:, c]):
            if b - a + 1 < span:
                continue
            if common[a:b].mean() > 0.35:
                continue
            events.append((a - 1, b))
            flat[a - 1 : b, c] = True
        spans.append(events)
    short = (same & ~flat).sum(0) / np.maximum(1, (np.isfinite(x) & ~flat).sum(0))
    return flat, spans, short


def review(
    ev,
    y,
    flags,
    masked,
    share=0.002,
    prior=0.45,
    mode="combo",
    weight=0.88,
    require=0.0,
    span=10,
    allow=0,
    valid=0.3,
    smart=False,
    minimum=0.04,
    maxspan=2.5,
):
    x = ev.x
    if not hasattr(ev, "plateaux"):
        ev.plateaux = {}
    if span not in ev.plateaux:
        flat, spans, p = candidates(ev, span)
        mean, coverage = censored_mean(x, flat, 225)
        ev.plateaux[span] = flat, spans, p, mean, coverage
    flat, spans, p, mean, coverage = ev.plateaux[span]
    active = p < 0.18
    # Repeated asynchronous freezes are required across active signals.
    if active.sum() < 2 or np.mean(flat[:, active]) < share:
        return 0
    if sum(len(spans[c]) >= 3 for c in np.flatnonzero(active)) < 2:
        return 0
    if smart:
        if not hasattr(ev, "mobility"):
            ev.mobility = med(abs(np.diff(x, axis=0))) / ev.s
            ev.lower = np.nanquantile(x, 0.015, axis=0)
            ev.common_floor = ((x <= ev.lower) & (x < ev.m - 3 * ev.s)).sum(1)
        if np.nanpercentile(ev.mobility, 75) < minimum:
            return 0
        lens = [b - a for c in np.flatnonzero(active) for a, b in spans[c]]
        max_length = max(30, maxspan * np.quantile(lens, 0.75))
    f = masked["flat"]
    count = 0
    for c in range(x.shape[1]):
        if p[c] > prior or len(spans[c]) < 3:
            continue
        for a, b in spans[c]:
            if b - a > 768:
                continue
            v = x[a, c]
            if smart:
                if ev.mobility[c] < minimum and p[c] < 0.18:
                    continue
                if b - a > max_length:
                    continue
                if v <= ev.lower[c] and (p[c] > 0.18 or np.mean(ev.common_floor[a:b] >= 2) > 0.15):
                    continue
                if p[c] > 0.3 and min(a, len(y) - b) >= 8:
                    left = med(x[a - 8 : a, c])
                    right = med(x[b : b + 8, c])
                    if min(abs(v - left), abs(v - right)) < 0.4 * ev.s[c]:
                        continue
            if allow == 0 and np.mean(abs(y[a:b, c] - v) > 0.15 * ev.s[c]) > 0.5:
                continue
            # Long visits near a typical state may be genuine on step-like channels.
            if p[c] > 0.18 and abs(v - ev.m[c]) < valid * ev.s[c]:
                continue
            u = f[a:b, c]
            z = ev.gb[a:b, c]
            local = np.where(coverage[a:b, c] > 0.07, mean[a:b, c], u)
            if abs(np.mean(z - u)) > 2 * ev.s[c] and p[c] > 0.18:
                continue
            if mode == "blend":
                target = 0.6 * local + 0.25 * z + 0.15 * u if p[c] > 0.22 else 0.5 * z + 0.5 * u
            elif mode == "new":
                target = u
            elif mode == "old":
                target = z
            elif mode == "local":
                target = local
            elif mode == "avg":
                target = (z + u) * 0.5
            else:
                target = 0.4 * u + 0.35 * z + 0.25 * local
            if np.mean((z - v) * (u - v) > 0) < require:
                continue
            d = (target - v) * weight
            if np.mean(abs(d)) < 0.20 * ev.s[c]:
                continue
            y[a:b, c] = v + d
            flags[a:b, c] = True
            count += 1
    return count
