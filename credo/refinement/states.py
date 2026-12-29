"""Review candidate transitions using the observation on each side."""

import numpy as np
from scipy.special import softmax
from scipy.ndimage import uniform_filter1d
from credo.proposals.repair import runs, spread
from credo.continuity.continuity import motion, profile


def edges(x, y):
    # Each possible change point is a prior hypothesis. Estimate its likelihood
    # from other row repairs at similar levels of this sensor.
    mask = (y != x).any(1)
    if mask.sum() < 100 or motion(profile(x, y)[2]) != "idle":
        return []
    t = np.flatnonzero(~mask)
    left, right = t[:-1], t[1:]
    m = (right - left > 1) & (right - left <= 16)
    left, right = left[m], right[m]
    delta = abs(x[right] - x[left])
    base = x[~mask]
    span = np.ptp(base, axis=0).clip(1e-10)
    ref = np.quantile(abs(np.diff(base, axis=0)), 0.97, axis=0)
    large = delta > np.maximum(0.14 * span, 8 * ref)
    res = []
    for row, c in zip(*np.where(large)):
        a, b = left[row], right[row]
        lo, hi = x[a, c], x[b, c]
        u = x[a + 1 : b, c]
        if a < 5 or b + 5 >= len(x):
            continue
        if np.ptp(y[a - 5 : a + 1, c]) + np.ptp(y[b : b + 6, c]) > 0.25 * abs(hi - lo):
            continue
        old = y[mask, c]
        obs = x[mask, c]
        scale = np.ptp(x[:, c]).clip(1e-10)
        # Kernel density estimated only from other rows.
        valid = (np.flatnonzero(mask) <= a) | (np.flatnonzero(mask) >= b)

        def loglike(value):
            weights = np.exp(-0.5 * ((old - value) / (0.09 * scale)) ** 2) * valid
            lik = np.exp(-0.5 * ((obs[None, :] - u[:, None]) / (0.055 * scale)) ** 2)
            return np.log((lik @ weights + 1.0) / (weights.sum() + 8.0))

        odds = loglike(lo) - loglike(hi)
        mass = np.r_[0.0, np.cumsum(odds)]
        res.append((a, b, c, lo, hi, mass))
    return res


def transitions(x, y, temp=0.50, alpha=1.0, proposals=None):
    z = y.copy()
    for a, b, c, lo, hi, m in edges(x, y) if proposals is None else proposals:
        right = np.cumsum(softmax(m / temp))[:-1]
        cand = lo + (hi - lo) * right
        z[a + 1 : b, c] = (1 - alpha) * z[a + 1 : b, c] + alpha * cand
    return z


def excursions(x, y):
    # Long continuous excursions that rise and fall gradually are unlikely to be an abrupt fault.
    s = spread(x)
    q = abs((y - x) / s)
    out = []
    for c in range(x.shape[1]):
        w = x[:, c]
        if np.mean(np.diff(w) == 0) < 0.18:
            continue
        edit = np.isfinite(w) & (q[:, c] > 0.5)
        for a, b in runs(edit):
            if b - a < 14 or a < 1 or b >= len(x):
                continue
            v = w[a:b]
            sign = np.sign(np.median(v - y[a:b, c]))
            apart = sign * (v - y[a:b, c]) / s[c]
            if np.mean(apart > 0) < 0.92:
                continue
            width = b - a
            top = np.quantile(apart, 0.90)
            k = np.argmax(apart)
            # Test recovery on either side of the peak.
            if top < 2 or k < 3 or k >= width - 3:
                continue
            d = np.diff(v) * sign / s[c]
            # Require the local sequence to retain the characteristic dwell-and-move dynamics.
            dwell = list(runs(d == 0))
            if len(dwell) < 3 or np.mean(d == 0) < 0.14:
                continue
            rise = (np.maximum(0.0, d[:k])).sum()
            fall = (np.maximum(0.0, -d[k:])).sum()
            amp1 = (v[k] - v[0]) * sign / s[c]
            amp2 = (v[k] - v[-1]) * sign / s[c]
            if min(amp1, amp2) < 0.22 * top:
                continue
            shape = min(amp1 / max(rise, 1e-8), amp2 / max(fall, 1e-8))
            up = np.max(d[:k]) / amp1
            down = -np.min(d[k:]) / amp2
            # Repair an internal stuck plateau with a bridge, preserving the rest of the excursion.
            z = v.copy()
            for l, h in runs(d == 0):
                if h - l >= 9 and l > 0 and h + 1 < width:
                    z[l : h + 2] = np.linspace(z[l], z[h + 1], h + 2 - l)
            out.append((a, b, c, top, shape, up, down, z))
    return out


def plant(x, y, threshold=0.52, alpha=1, items=None):
    v = y.copy()
    for a, b, c, top, shape, up, down, z in excursions(x, y) if items is None else items:
        if shape >= threshold and max(up, down) < 0.64:
            v[a:b, c] += alpha * (z - v[a:b, c])
    return v
