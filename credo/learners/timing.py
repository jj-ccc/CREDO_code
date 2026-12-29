"""Test a local clock discontinuity using signed lag correlations, peer timing and jump costs.

Only local second moments of increments are used for the clock hypothesis.
Both time directions compete. A clock change is not treated as a context replacement.
"""

import numpy as np
from .clock import signals
from credo.proposals.repair import spread


def rolling(v, L):
    y = np.empty(len(v) + 1, dtype=float)
    y[0] = 0
    np.cumsum(v, dtype=float, out=y[1:])
    return y[L:] - y[:-L]


def resets(u, scale, low=6, high=48):
    # Moving normalized autocorrelation of a locally nonstationary velocity
    # process. Exclude edges carrying no dynamic information.
    n = len(u)
    dx = np.diff(u, prepend=u[:1])
    f = np.nan_to_num(np.arcsinh(dx / scale)).clip(-3.0, 3.0)
    candidates = []
    for k in range(low, high + 1):
        a = f[1:-k]
        b = f[k + 1 :]
        L = k - 1
        power = rolling(a * a + b * b, L)
        cov = rolling(a * b, L)
        valid = (power > 0.48 * L) & (2 * cov > 0.86 * power) & (abs(f[k : n - k + 1]) > 0.28)
        ii = np.flatnonzero(valid)
        if not len(ii):
            continue
        values = 2 * cov[ii] / power[ii]
        starts = ii + k
        first = f[ii[:, None] + np.arange(1, k)]
        second = f[starts[:, None] + np.arange(1, k)]
        active = np.minimum(abs(first), abs(second))
        mass = first**2 + second**2
        eff = mass.sum(1) ** 2 / (mass**2).sum(1)
        diverse = np.minimum(np.std(first, 1), np.std(second, 1))
        flips = np.sum((first > 0) & (second > 0), 1)
        for j, t in enumerate(starts):
            if eff[j] < max(2.65, 0.19 * L) or diverse[j] < 0.4:
                continue
            if not ((active[j] > 0.2).sum() >= max(4, 0.5 * L)):
                continue
            # Dense stationary oscillations are not local phase changes.
            if not np.isfinite(u[t - k : t + k]).all():
                continue
            if len(candidates) > 3000:
                return []
            candidates.append((t, k, values[j], eff[j], abs(f[t])))
    return candidates


def boundary(v, ref, raw, rho, scale, t, k, span=420):
    # Orient the series so the suspected discontinuity is to the right.
    n = len(v)
    start = max(1, t - span)
    last = t - k - max(12, k // 2)
    if last <= start:
        return
    s = np.arange(start, last)
    i = np.arange(start + k, t)
    # Local evidence that peer-predicted innovations have more likely timing
    # at the new phase. Support the far endpoint with a separate jump cost.
    before = ref[i] * v[i]
    after = ref[i] * v[i - k]

    def suffix(v):
        return np.cumsum(v[::-1])[::-1][: len(s)]

    length = t - s - k
    gain = suffix(after - before)
    power = np.sqrt(suffix(ref[i] ** 2) * suffix(v[i - k] ** 2)).clip(min=1.0)
    corr = suffix(after) / power
    jump = abs(raw[s] - raw[s - 1]) / scale
    local = np.nan_to_num(abs(np.diff(raw[start - 1 : t])))
    typical = np.median(local)
    ratio = jump * scale / max(typical, scale * 0.5)
    smooth = np.log1p(np.minimum(25.0, ratio))
    score = (rho * gain - 0.45 * rho * rho * length) / max(0.28, 1 - rho**2) + 2.2 * smooth
    score -= 0.008 * length
    score[~np.isfinite(score)] = -1.0e5
    j = np.argmax(score)
    if score[j] < 0:
        return
    return s[j], gain[j] / np.sqrt(length[j]), corr[j], ratio[j], score[j]


def candidates(x, low=6, high=48):
    n, C = x.shape
    sd = np.maximum(
        spread(np.diff(x, axis=0)) * 0.35,
        np.nanquantile(abs(np.diff(x, axis=0)), 0.70, axis=0),
    )
    v, p, rho = signals(x)
    out = []
    for c in range(C):
        if sd[c] < 1.0e-9:
            continue
        values = x[:, c]
        if np.mean(np.diff(values) == 0) > 0.91:
            continue
        u = v[:, c].astype(float)
        ref = p[:, c].astype(float)
        r = min(0.94, max(0.045, float(rho[c])))
        for t, k, coef, eff, transition in resets(values, sd[c], low=low, high=high):
            for rev in (False, True):
                if rev:
                    stats = boundary(
                        -np.roll(u[::-1], 1),
                        -np.roll(ref[::-1], 1),
                        values[::-1],
                        r,
                        sd[c],
                        n - t,
                        k,
                    )
                else:
                    stats = boundary(u, ref, values, r, sd[c], t, k)
                if stats is None:
                    continue
                s, adv, corr, jump, total = stats
                if rev:
                    a, b, delta = t, n - s, k
                else:
                    a, b, delta = s, t, -k
                out.append(
                    (
                        int(c),
                        int(a),
                        int(b),
                        int(delta),
                        float(coef),
                        float(eff),
                        float(transition),
                        r,
                        float(adv),
                        float(corr),
                        float(jump),
                        float(total),
                    )
                )
    return sorted(out, key=lambda q: -q[-1])


def align(
    x,
    items,
    scale,
    cut=0.97,
    min_eff=4.0,
    change=0.2,
    adv=1.5,
    peer=0.24,
    jump=4.0,
    seam=0.8,
    prior=0.12,
    seek=1.0,
    bridge=False,
):
    mask = np.zeros_like(x, bool)
    y = x.copy()
    chosen = []
    for c, a, b, d, k, eff, rev, rho, h, corr, j, total in items:
        if k < cut or eff < min_eff or rev < seam:
            continue
        if rho < prior or h < adv or corr < peer or j < jump or total < seek:
            continue
        if mask[a:b, c].any():
            continue
        t = np.arange(max(a, a - d), min(b, b - d))
        old = x[t, c]
        new = x[t + d, c]
        ok = np.isfinite(old) & np.isfinite(new)
        if ok.mean() < 0.95:
            continue
        if np.mean(abs(new[ok] - old[ok])) < change * scale[c]:
            continue
        y[t[ok], c] = new[ok]
        if bridge and a > 0 and b < len(x) and np.isfinite(x[a - 1 : b + 1, c]).all():
            if d < 0:
                y[a : a - d, c] = np.linspace(x[a - 1, c], x[a, c], 2 - d)[1:-1]
            else:
                y[b - d : b, c] = np.linspace(x[b - 1, c], x[b, c], 2 + d)[1:-1]
        mask[a:b, c] = True
        chosen.append((c, a, b, d))
    return y, chosen


def evidence(x, items):
    """Compare local phase coherence to background rhythms.

    An instrument with a level change should be repaired as such, even if its
    velocity is periodic. Clock changes conserve the local distribution of values.
    """
    step = spread(np.diff(x, axis=0))
    result = []
    for item in items:
        c, a, b, d, k, eff, rev, rho, h, corr, j, total = item
        if k < 0.9 or eff < 2.9 or rho < 0.025:
            continue
        if total < 2 or h < -0.25:
            continue
        t = a if d > 0 else b
        length = abs(d)
        v = x[t - length : t + length, c]
        left = v[:length]
        right = v[length:]
        scale = max(np.std(v), step[c] * 0.2)
        offset = abs(np.mean(left) - np.mean(right)) / scale
        if offset > 0.22:
            continue
        # Compare the moment at the proposed reset to ordinary local
        # periodicity at the same lag. Penalize harmonics.
        lo = max(0, t - 4 * length)
        hi = min(len(x), t + 4 * length)
        u = np.diff(x[lo:hi, c])
        w = np.nan_to_num(np.arcsinh(u / max(step[c], 1.0e-8)))
        pre = max(1, t - length - lo - 1)
        post = min(t + length - lo, len(w))

        def cor(z):
            if len(z) < length + 3:
                return 0.0
            return (
                2
                * np.dot(z[:-length], z[length:])
                / max(0.001, np.sum(z[:-length] ** 2 + z[length:] ** 2))
            )

        bg = max(cor(w[:pre]), cor(w[post:]))
        innovation = np.r_[np.diff(left), np.diff(right)]
        prod = abs(np.mean(innovation)) / max(step[c] * 0.1, np.std(innovation))
        density = np.mean(abs(innovation) > 0.15 * step[c])
        jump = abs(left[-1] - right[0]) / max(0.08 * step[c], np.std(innovation))
        harmonic = np.std(abs(innovation)) / max(0.1 * step[c], np.mean(abs(innovation)))
        result.append(
            (
                *item,
                float(offset),
                float(bg),
                float(prod),
                float(density),
                float(jump),
                float(harmonic),
            )
        )
    return result


def resolve(
    x,
    items,
    scale,
    cut=0.972,
    offset=0.06,
    bg=0.54,
    adv=0.55,
    jump=1.2,
    minlen=8,
    change=0.2,
    adaptive=False,
    bridge=True,
    support=0.0,
    harmonic=0.20,
    entropy=3.5,
    mutual=True,
):
    step = spread(np.diff(x, axis=0))
    signal = np.minimum(scale, step * 1.6) if adaptive else scale
    candidates = []
    for item in items:
        (
            c,
            a,
            b,
            d,
            k,
            eff,
            rev,
            rho,
            h,
            corr,
            j,
            total,
            off,
            rhythm,
            trend,
            density,
            j2,
            harm,
        ) = item
        if abs(d) < minlen or k < cut or eff < entropy or off > offset or rhythm > bg or harm < harmonic:
            continue
        if h < adv or j < jump or corr < support:
            continue
        if j2 < 0.45 or trend > 1.1:
            continue
        candidates.append(item[:12])
    return align(
        x,
        candidates,
        signal,
        cut=cut,
        min_eff=entropy,
        change=change,
        adv=adv,
        peer=support,
        jump=jump,
        seam=0.27,
        prior=0.025,
        seek=2.0,
        bridge=bridge,
    )
