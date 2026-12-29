"""Additional decisions after CREDO v7. Only observed measurements and frozen model evidence enter this module."""

from pathlib import Path
import warnings
import numpy as np
from credo.manifold.prep import robust_params


def runs(b):
    edges = np.diff(np.r_[False, b, False].astype(np.int8))
    return zip(np.flatnonzero(edges > 0), np.flatnonzero(edges < 0))


def med(x, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(x, axis=axis)


def spread(x):
    s = 1.4826 * med(abs(x - med(x)))
    return np.maximum(np.maximum(s, 0.10 * np.nanstd(x, axis=0)), 1e-12)


class Evidence:
    def __init__(self, x, art, scale_floor=False):
        self.x = x
        self.art = Path(art)
        self.m, q = robust_params(x, np.isfinite(x), floor=scale_floor)
        self.s = spread(x)
        with np.load(self.art / "state_r2s.npz") as f:
            self.gb = f["g_blk"] * q + self.m
            self.gl = f["g_loc"] * q + self.m
            self.mask = f["M1"]
        self.stair = (np.diff(x, axis=0) == 0).sum(0) >= 0.30 * np.maximum(
            1, (np.isfinite(x[1:]) & np.isfinite(x[:-1])).sum(0)
        )


def delayed(ev, y, flags, thr=8.0, quorum=3):
    """A flat sensor steps late relative to a persistent multi-sensor transition.
    Use the peer transition to time an offset ramp between the sensor's two observed levels.
    Require an unusual VAE block innovation plus support from distinct peers before release.
    """
    x, gb, s = ev.x, ev.gb, ev.s
    log = []
    for c in np.flatnonzero(ev.stair):
        v = x[:, c]
        edges = np.flatnonzero(np.r_[True, np.diff(v) != 0, True])
        for a, b in zip(edges[:-1], edges[1:]):
            if b - a < 16 or b - a > 512 or b + 8 > len(v) or a < 8 or not np.isfinite(v[a]):
                continue
            if not np.isfinite(v[b]) or abs(v[b] - v[a]) < thr * s[c]:
                continue
            lo = med(x[a - 6 : a + 2])
            hi = med(x[b : b + 8])
            lo[c] = v[a]
            step = hi - lo
            if not np.isfinite(step[c]) or abs(step[c]) < thr * s[c]:
                continue
            if np.sum(abs(v[b : b + 8] - hi[c]) < 0.15 * abs(step[c])) < 6:
                continue
            if abs(v[b] - hi[c]) > 0.3 * abs(step[c]):
                continue
            innov = med(abs(v[b : b + 8] - gb[b : b + 8, c]))
            if not np.isfinite(innov) or innov < max(2 * s[c], 0.2 * abs(step[c])):
                continue
            peers = np.flatnonzero((np.arange(x.shape[1]) != c) & (abs(step) > thr * s))
            # Independent per-peer transition times; no use of another part of this channel as a pattern.
            hits = []
            for j in peers:
                u = (x[a - 6 : b + 8, j] - lo[j]) / step[j]
                if np.isfinite(u).mean() < 0.7:
                    continue
                pre = med(u[:6])
                post = med(u[-16:-8])
                if not (abs(pre) < 0.2 and abs(post - 1) < 0.25):
                    continue
                loss = np.where(np.isfinite(u), np.clip(u, -0.25, 1.25) - 0.5, 0)
                k = int(np.argmin(np.cumsum(loss))) + 1
                if not (5 <= k <= len(u) - 16):
                    continue
                if not (med(abs(u[:k])) < 0.2 and med(abs(1 - u[k:])) < 0.25):
                    continue
                hits.append(a - 6 + k)
            if len(hits) < quorum:
                continue
            support = max(([i for i in hits if abs(i - t) <= 6] for t in hits), key=len)
            if len(support) < quorum:
                continue
            t = int(round(np.median(support)))
            left = max(a, t - 5)
            correction = step[c] * np.clip((np.arange(left, b) - t + 5.0) / 10.0, 0.0, 1.0)
            if np.mean(abs(correction)) < 0.2 * s[c]:
                continue
            yy = v[left:b] + correction
            y[left:b, c] = yy
            flags[left:b, c] = abs(correction) > 0
            log.append(
                dict(
                    ch=int(c),
                    span=[int(left), int(b)],
                    peers=len(support),
                    ratio=float(innov / s[c]),
                )
            )
    return log


def refine(ev, y, flags, mode, opts):
    y = y.copy()
    flags = flags.copy()
    log = {}
    if mode != "rowonly" and "protect" in opts:
        log["protect"] = protect(ev, y, flags, mode, **opts["protect"])
    before = y.copy()
    for kind in ("noise", "block"):
        if mode != "rowonly" and kind in opts:
            options = dict(opts[kind])
            used = np.count_nonzero((y != before) & np.isfinite(ev.x)) / max(1, np.isfinite(ev.x).sum())
            options["cap"] = min(options.get("cap", 0.05), max(0.0, 0.05 - used))
            log[kind] = confirm(ev, y, flags, mode, kind=kind, **options)
    if mode == "fwide" and "excursion" in opts:
        log["excursion"] = excursion(ev, y, flags, **opts["excursion"])
    if mode != "rowonly" and "delay" in opts:
        log["delay"] = delayed(ev, y, flags, **opts["delay"])
    if mode == "rowonly" and "row" in opts:
        log["row"] = row_guard(ev, y, flags, **opts["row"])
    return y, flags, log


def row_guard(ev, y, flags, cut=0.94, vae=0.6, clip=2.5):
    """Veto a whole-row correction when a nearby row has the same multivariate displacement
    and the VAE also records the sustained direction. Clip channel leverage before comparing."""
    x = ev.x
    w = np.any(y != x, axis=1)
    idx = np.flatnonzero(w)
    if len(idx) < 30:
        return 0
    d = x - y
    scale = 1.4826 * med(abs(d[w]))
    active = scale > 1e-10 * ev.s
    if active.sum() < 6:
        return 0

    def unit(a):
        a = np.clip(a[:, active] / scale[active], -clip, clip)
        return a / np.maximum(1e-10, np.linalg.norm(a, axis=1, keepdims=True))

    dr = unit(d)
    br = unit(x - ev.gb)
    veto = np.zeros(len(idx), bool)
    for h in [-3, -2, -1, 1, 2, 3]:
        j = idx + h
        ok = (j >= 0) & (j < len(x))
        j = np.clip(j, 0, len(x) - 1)
        cos = np.sum(dr[idx] * dr[j], axis=1)
        agree = np.minimum(np.sum(dr[idx] * br[j], axis=1), np.sum(dr[j] * br[idx], axis=1))
        veto |= ok & w[j] & (cos >= cut) & (agree >= vae)
    chosen = idx[veto]
    y[chosen] = x[chosen]
    flags[chosen] = False
    return len(chosen)


def window(a, n):
    """Centred window sum, zero outside."""
    a = np.asarray(a, float)
    w = np.cumsum(np.pad(a, (n // 2 + 1, n - 1 - n // 2)))
    return w[n:] - w[:-n]


def confirm(
    ev,
    y,
    flags,
    mode,
    kind="block",
    mult=4.0,
    abs_min=0.5,
    width=24,
    agree=0.25,
    blend=0.75,
    weight=0.85,
    maxerr=0.25,
    allgood=False,
    support=0.5,
    minfrac=0.0,
    guard=True,
    density=0.0,
    cap=0.05,
    slow=False,
    certainty=0.0,
):
    """Look for sustained agreement of cross-channel errors with masked VAE innovations.
    Apply an ensemble on validated channels. Use VAE alone if the second view only confirms."""
    if not hasattr(ev, "cross"):
        from .conditional import fit

        ev.cross = fit(ev)
    p, valid = ev.cross
    noise = kind == "noise"
    x = ev.x
    if mode == "q1" and not noise:
        density = max(density, 0.01)
        # Frozen channels cannot provide reliable cross-channel evidence for their peers.
        if (
            np.isfinite(x) & (x != y) & np.vstack([np.zeros(x.shape[1], bool), np.diff(x, axis=0) == 0])
        ).mean() > 0.02:
            return 0
    ref = ev.gl if noise else ev.gb
    proposals = []
    for c in np.flatnonzero(~ev.stair):
        if not valid[c] and not allgood:
            continue
        ok = np.isfinite(p[:, c]) & np.isfinite(x[:, c]) & np.isfinite(ref[:, c])
        if ok.sum() < 128:
            continue
        s = ev.s[c]
        v = (x[:, c] - ref[:, c]) / s
        r = (x[:, c] - p[:, c]) / s
        mad = med(abs(r[ok]))
        vm = med(abs(v[ok]))
        if not (mad <= maxerr and vm < 0.6):
            continue
        r = np.where(ok, r, 0)
        v = np.where(ok, v, 0)
        th = max(mult * mad, abs_min)
        # Saturation prevents a single large innovation from selecting a whole window.
        a = np.minimum(abs(r) / th, 2)
        b = np.minimum(abs(v) / max(vm * 2, abs_min * 0.5), 2)
        evidence = np.minimum(a, b) * np.sign(v * r)
        hit = (
            (window(a, width) >= width)
            & (window(evidence, width) >= agree * width)
            & (window(ok, width) > 0.90 * width)
        )
        if noise:
            # Require a rapid succession of sign changes, rather than a level disagreement.
            flips = np.r_[False, (r[1:] * r[:-1] < 0)]
            hit &= window(flips, width) > width * 0.34
        if slow and not noise:
            hit &= window(np.r_[False, r[1:] * r[:-1] < 0], width) < 0.3 * width
        if guard:
            # A frozen plateau and its immediate boundaries are reserved for the stuck operator.
            eq = np.r_[False, np.diff(x[:, c]) == 0]
            hit &= window(eq, width) < width * 0.32
        if hit.sum() < minfrac * len(x):
            continue
        for l, h in runs(hit):
            if h - l < width // 3:
                continue
            i = np.arange(l, h)
            i = i[ok[i]]
            if not len(i):
                continue
            # Keep prior v7 repairs if the new proposal contradicts them.
            u = (y[i, c] - x[i, c]) / s
            dir_v = v[i] + u
            dir_p = r[i] + u
            trust = dir_v * dir_p > 0
            if trust.mean() < support:
                continue
            # Do not spread a confident interval to its weak interior or flanks.
            if certainty:
                trust &= (abs(dir_p) >= certainty * th) & (
                    abs(dir_v) >= certainty * max(vm * 2, abs_min * 0.5)
                )
            w = blend if valid[c] else 1.0
            step = weight * (dir_v * w + dir_p * (1 - w))
            step = np.where(trust, step, 0.0)
            step = np.sign(step) * np.minimum(abs(step), 1.25 * np.minimum(abs(dir_v), abs(dir_p)))
            if noise:
                step[abs(step) < 0.20 * abs(dir_v)] = 0
            if np.sum(abs(step)) / (h - l) < 0.2:
                continue
            proposals.append((c, i, step))
    n = sum(np.count_nonzero(a[2]) for a in proposals)
    if n < density * x.size:
        return 0
    # Budget on additional writes, counting even genuine repairs towards the cap.
    remaining = int(cap * np.isfinite(x).sum())
    accepted = 0
    for c, i, step in sorted(proposals, key=lambda a: -np.mean(a[2] ** 2)):
        cost = np.count_nonzero(step)
        if cost > remaining:
            continue
        accepted += 1
        remaining -= cost
        y[i, c] -= step * ev.s[c]
        flags[i[step != 0], c] = True
    return accepted


def protect(
    ev,
    y,
    flags,
    mode,
    rare=6.0,
    peers=3,
    pad=32,
    quiet=0.001,
    tail=0.0,
    stable=False,
    target_min=0.0,
):
    """Withhold isolated edits in quiet runs. In the wide branch, protect sustained
    multichannel excursions on stair channels, where the usual VAE prior can be unreliable."""
    x, s = ev.x, ev.s
    touched = np.isfinite(x) & (y != x)
    if mode == "q1":
        revoke = touched if touched.mean() < quiet else np.zeros_like(touched)
    else:
        revoke = np.zeros_like(touched)
        extreme = abs(x - ev.m) > rare * s
        cohort = extreme.sum(axis=1)
        for c in np.flatnonzero(ev.stair):
            system = window((cohort - extreme[:, c]) >= peers, 2 * pad + 1) >= 8
            if tail > 0:
                u = abs(x[:, c] - ev.gb[:, c]) > tail * s[c]
                system |= window(u, 2 * pad + 1) > pad
            for a, b in runs(touched[:, c]):
                if stable:
                    if med(abs(x[a:b, c] - ev.m[c])) < target_min * s[c]:
                        continue
                    if med(abs(x[a:b, c] - y[a:b, c])) < 2 * s[c]:
                        continue
                    left = med(abs(x[max(a - pad, 0) : a, c] - ev.m[c])) if a else 0
                    right = med(abs(x[b : b + pad, c] - ev.m[c])) if b < len(y) else 0
                    flat = np.std(x[a:b, c]) < s[c] and b - a >= 8
                    continued = max(left, right) > rare * s[c] and min(left, right) > rare * s[c] / 2
                    if not (flat or continued):
                        continue
                if np.mean(system[a:b]) >= 0.5 and med(abs(x[a:b, c] - ev.m[c])) > rare * s[c]:
                    revoke[a:b, c] = True
    y[revoke] = x[revoke]
    flags[revoke] = False
    return int(revoke.sum())


def excursion(ev, y, flags, thr=10.0, sync=3):
    # A transient extreme, individually implausible under the block VAE, with typical
    # levels on both sides. Neighbouring channels must not support a shared state change.
    x = ev.x
    z = (x - ev.m) / ev.s
    extreme = abs(z) > thr
    n = extreme.sum(1)
    edits = 0
    for c in np.flatnonzero(ev.stair):
        far = abs(z[:, c]) > thr * 0.7
        group = window(far, 11) >= 3
        for a, b in runs(group):
            if b - a < 12 or b - a > 256 or a < 16 or b + 16 > len(x):
                continue
            if not np.isfinite(x[a:b, c]).all():
                continue
            if np.mean((n[a:b] - extreme[a:b, c]) >= sync) > 0.2:
                continue
            if np.mean(extreme[a:b, c]) < 0.25:
                continue
            sides = np.r_[z[a - 16 : a, c], z[b : b + 16, c]]
            if np.isfinite(sides).sum() < 24 or np.nanpercentile(abs(sides), 80) > thr / 3:
                continue
            # Agreement of the VAE with visible context is required throughout.
            ref = ev.gb[a:b, c]
            if np.percentile(abs((ref - ev.m[c]) / ev.s[c]), 80) > thr / 3:
                continue
            if np.std(z[a:b, c]) < thr * 0.4:
                continue
            i = np.arange(a, b)
            i = i[abs((y[i, c] - ev.m[c]) / ev.s[c]) > thr * 0.5]
            if len(i) < 3 or np.mean(abs(y[i, c] - ev.gb[i, c])) < 0.2 * ev.s[c]:
                continue
            y[i, c] = ev.gb[i, c]
            flags[i, c] = True
            edits += len(i)
    return edits
