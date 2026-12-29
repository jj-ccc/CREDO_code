"""Find local phase changes by the joint timing of peer innovations.

The independent reference for each channel is made only from other sensors.
Withholding the candidate channel prevents a search for copied subsequences.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from .spectrum import linear
from credo.proposals.repair import spread


def signals(x, period=1):
    z = linear(x)
    if period > 1:
        z = gaussian_filter1d(z, period * 0.45, axis=0)
    d = np.diff(z, axis=0, prepend=z[:1])
    mask = np.isfinite(x) & np.roll(np.isfinite(x), 1, axis=0)
    d -= np.median(d, axis=0)
    # Compress extremes for a local circular correlation test.
    sig = np.maximum(np.quantile(abs(d), 0.70, axis=0), 0.22 * spread(d))
    a = np.arcsinh(d / np.maximum(1e-9, sig))
    a = np.where(mask, a, 0.0)
    a -= a.mean(0)
    a = (a / np.maximum(0.05, a.std(0))).clip(-2.8, 2.8)
    a /= np.maximum(0.5, a.std(0))
    cov = (a.T @ a) / len(a)
    omega = np.linalg.inv(cov + 0.055 * np.eye(a.shape[1]))
    coef = -omega / np.diag(omega)
    np.fill_diagonal(coef, 0.0)
    pred = a @ coef
    pred /= np.maximum(0.001, pred.std(0))
    return a.astype("float32"), pred.clip(-3, 3).astype("float32"), np.mean(pred * a, 0)


def scan(u, p, w, d, step):
    starts = np.arange(d, len(u) - w - d, step)
    seek = np.lib.stride_tricks.sliding_window_view(u, w)
    peer = np.lib.stride_tricks.sliding_window_view(p, w)[starts]
    # Group adjacent offsets into one vectorized dot product.
    out = np.empty((len(starts), 2 * d + 1), np.float32)
    for j in range(0, len(starts), 512):
        ii = starts[j : j + 512]
        ix = np.arange(ii[0] - d, ii[-1] + d + 1)
        xx = seek[ix]
        sub = np.lib.stride_tricks.sliding_window_view(xx, 2 * d + 1, axis=0)[::step]
        out[j : j + len(ii)] = np.einsum("bw,bwk->bk", peer[j : j + len(ii)], sub)
    dx = np.cumsum(np.r_[0.0, u.astype(float) ** 2])
    ii = starts[:, None] + np.arange(-d, d + 1)
    denom = np.sqrt(
        np.maximum(0.15 * w, (dx[ii + w] - dx[ii]))
        * np.maximum(0.15 * w, np.sum(peer * peer, 1))[:, None]
    )
    return starts, out / denom


def events(x, windows=(56, 112, 208), d=40, views=(1, 3), low=0.12, minimum=1.6):
    T, C = x.shape
    vs = [signals(x, s) for s in views]
    out = []
    for c in range(C):
        rhos = np.array([rho[c] for a, p, rho in vs])
        if np.max(rhos) < low:
            continue
        weights = np.maximum(rhos - 0.04, 0.0) / np.sqrt(views)
        weights /= weights.sum()
        p_rho = np.dot(rhos, weights)
        for w in windows:
            vals = 0.0
            for (a, p, _), k in zip(vs, weights):
                if k == 0:
                    continue
                starts, y = scan(
                    np.ascontiguousarray(a[:, c]),
                    np.ascontiguousarray(p[:, c]),
                    w,
                    d,
                    w // 5,
                )
                vals = vals + k * y
            ids = np.argmax(vals, axis=1)
            top = vals[np.arange(len(ids)), ids]
            contrast = top - vals[:, d]
            second = np.max(
                np.where(abs(np.arange(2 * d + 1) - ids[:, None]) > 2, vals, -np.inf),
                axis=1,
            )
            # A lag must be better than zero and better than background lags.
            separation = top - np.median(vals, axis=1)
            sharp = top - second
            sharp0 = top - np.partition(vals, -2, axis=1)[:, -2]
            gain = (contrast * 0.5 + separation * 0.35 + sharp * 0.15) * np.sqrt(w)
            for i in np.flatnonzero((gain > minimum) & (contrast > 0.13) & (top > 0.19)):
                delta = int(ids[i] - d)
                mid = int(starts[i] + w // 2)
                # Refine each boundary with the cumulative advantage of the candidate delay.
                idx = np.arange(max(d, mid - w), min(T - d, mid + w))
                adv = 0.0
                for (a, p, _), k in zip(vs, weights):
                    adv += k * (a[idx + delta, c] - a[idx, c]) * p[idx, c]
                acc = np.cumsum(adv - 0.035)
                split = int(np.searchsorted(idx, mid))
                q0 = int(np.argmin(acc[: max(1, split - w // 8)]))
                q1 = int(np.argmax(acc[split + w // 8 :])) + split + w // 8
                left, right = idx[q0] + 1, idx[q1] + 1
                if left + abs(delta) + 6 >= right:
                    continue
                out.append(
                    (
                        c,
                        int(left),
                        int(right),
                        delta,
                        float(gain[i]),
                        float(contrast[i]),
                        float(top[i]),
                        float(sharp[i]),
                        float(p_rho),
                        float(sharp0[i]),
                        w,
                    )
                )
    return sorted(out, key=lambda r: -r[4])


def align(
    x,
    ev,
    scale,
    score=3.5,
    gap=0.35,
    corr=0.4,
    sharp=0.05,
    reliable=0.2,
    threshold=0.2,
    mutual=True,
    precision=0.0,
):
    repaired = x.copy()
    taken = np.zeros(x.shape, bool)
    chosen = []
    for c, a, b, d, g, h, m, s, r, k, w in ev:
        if g < score:
            break
        if h < gap or m < corr or s < sharp or r < reliable or k < precision:
            continue
        if taken[a:b, c].any():
            continue
        if mutual and taken[a:b].any(axis=1).mean() > 0.45:
            continue
        t = np.arange(max(a, a - d), min(b, b - d))
        y = x[t + d, c]
        ok = np.isfinite(y) & np.isfinite(x[t, c])
        if ok.mean() < 0.95:
            continue
        t = t[ok]
        y = y[ok]
        if np.mean(abs(y - x[t, c])) < threshold * scale[c]:
            continue
        repaired[t, c] = y
        taken[a:b, c] = True
        chosen.append((c, a, b, d))
    return repaired, chosen


def verify(x, events, minimum=5, max_seam=72):
    """Boundary check for an independently inferred nonzero peer phase.

    Test the local autocorrelation of the increment process at the proposed
    phase discontinuity and require a transition with the expected reversal.
    The lag estimate is fixed by the other-channel predictor. The boundary
    statistic neither identifies a donor interval nor supplies replacement values.
    """
    n = len(x)
    d = np.diff(x, axis=0, prepend=x[[0]])
    sd = np.maximum(0.22 * spread(d), np.nanquantile(abs(d), 0.70, axis=0))
    dx = np.nan_to_num(np.arcsinh(d / sd)).clip(-3.0, 3.0)
    candidates = []
    for c, a, b, lag, strength, diff, r, ambiguity, rho, sharp, width in events:
        k = abs(lag)
        if k < minimum or rho < 0.14 or diff < 0.17 or strength < 1.95:
            continue
        if rho < 0.22 and strength < 2.5:
            continue
        center = a if lag > 0 else b
        radius = min(max_seam, int(0.55 * width))
        lo = max(k, center - radius)
        hi = min(n - k, center + radius)
        if hi <= lo:
            continue
        v = dx[lo - k + 1 : hi + k - 1, c]
        L = hi - lo

        def windows(t):
            s = np.r_[0.0, np.cumsum(t)]
            return s[k - 1 : k - 1 + L] - s[:L]

        first = v[:-k]
        second = v[k:]
        energy = first**2 + second**2
        power = windows(energy)
        agree = 2 * windows(first * second) / np.maximum(1.0e-6, power)
        # A nearly constant slope is not timing evidence.
        avg = windows(first + second)
        vary = power - avg**2 / (2 * (k - 1))
        length = power**2 / np.maximum(1.0e-5, windows(energy**2))
        reversal = abs(dx[lo:hi, c])
        valid = (vary > 0.32 * (k - 1)) & (length > max(2.2, 0.23 * (k - 1))) & (reversal > 0.4)
        keep = np.flatnonzero(valid & (agree > 0.74))
        if not len(keep):
            continue
        j = keep[
            np.argmax(
                agree[keep] + 0.04 * reversal[keep] - 0.10 * abs(lo + keep - center) / max(1, radius)
            )
        ]
        t = lo + j
        if lag > 0:
            a = t
        else:
            b = t
        if b - a < max(24, k + 8):
            continue
        candidates.append(
            (
                c,
                a,
                b,
                lag,
                strength,
                diff,
                r,
                ambiguity,
                rho,
                sharp,
                width,
                float(agree[j]),
                float(reversal[j]),
                float(length[j]),
            )
        )
    return candidates


def confirmed(
    x,
    seams,
    scale,
    cut=0.91,
    reset=0.75,
    score=2.5,
    threshold=0.2,
    minlength=3.0,
    minpeer=0.18,
    mutual=False,
):
    proposals = [
        a[:11]
        for a in seams
        if a[11] > cut and a[12] >= reset and a[13] >= minlength and a[8] >= minpeer
    ]
    return align(
        x,
        proposals,
        scale,
        score=score,
        gap=0.17,
        corr=0.19,
        sharp=0.0,
        reliable=0.14,
        threshold=threshold,
        mutual=mutual,
    )
