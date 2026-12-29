"""Select a waveform by recurrence and concentration of derivative energy."""

import numpy as np

EPS_RHO, EPS_KAPPA, LAG_MIN, LAG_MAX = 0.15, 0.70, 30, 3000


def fill(x):
    x = np.asarray(x, float)
    i = np.arange(len(x))
    m = np.isfinite(x)
    return np.interp(i, i[m], x[m]) if m.sum() > 1 else np.zeros(len(x))


def energy(X):
    out = []
    for c in range(X.shape[1]):
        d = np.diff(fill(X[:, c]), prepend=np.nan)
        d[0] = 0
        q = np.quantile(np.abs(d), 0.90)
        if q > 1e-12:
            out.append(np.minimum((d / q) ** 2, 9.0))
    e = np.mean(out, axis=0) if out else np.zeros(len(X))
    return np.convolve(e, np.ones(5) / 5, "same")


def statistics(X):
    """Return peak recurrence, its lag and energy share of the top fifth.

    The autocorrelation is computed on a smoothed derivative-energy series.
    Its strongest local maximum supplies the recurrence score. The energy
    share distinguishes short pulses from sustained oscillations.
    """
    e = energy(X)
    n = len(e)
    hi = min(LAG_MAX, n // 4)
    if e.sum() <= 0 or hi <= LAG_MIN:
        return 0.0, 0, 0.0
    z = e - e.mean()
    m = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(z, m)
    r = np.fft.irfft(f * np.conj(f), m)[: hi + 1]
    r = r / r[0]
    peaks = [j for j in range(LAG_MIN, hi) if r[j] >= r[j - 1] and r[j] > r[j + 1]]
    s = np.sort(e)[::-1]
    kappa = float(s[: n // 5].sum() / s.sum())
    if not peaks:
        return 0.0, 0, kappa
    P = max(peaks, key=lambda j: r[j])
    return float(r[P]), int(P), kappa


def is_pulse(x):
    rho, _, kappa = statistics(x)
    return rho >= EPS_RHO and kappa >= EPS_KAPPA


ROW_SHARE = 0.50
FUSION_RATE = 0.00385484
STUCK_RATE = 0.05786673


def decide_v6(x, judges):
    """Select the repair rule from observed signals and fitted evidence."""
    from .manifold.part_c2.row_stats import cell_row_stats

    row = float(cell_row_stats(judges, x)["d_row_star"])
    active = []
    hits = []
    stuck = []
    for j in range(x.shape[1]):
        o = np.isfinite(x[:, j])
        v = x[o, j]
        n = max(1, len(v))
        active.append(len(np.unique(v)) > 1)
        hits.append(np.sum(judges["lfdr_J3"][o, j] < 0.5) / n)
        run = np.diff(np.r_[0, np.flatnonzero(np.diff(v) != 0) + 1, len(v)])
        stuck.append(float(run[run > np.quantile(run, 0.99)].sum() / n))
    rate = float(np.mean(np.asarray(hits)[np.array(active) if any(active) else slice(None)]))
    if row >= ROW_SHARE:
        mode = "rowonly"
    elif rate < FUSION_RATE:
        mode = "q1"
    else:
        mode = "fwide"
    off = {str(i): {"stuck": 0} for i, t in enumerate(stuck) if t < STUCK_RATE}
    return dict(mode=mode, row_share=row, fusion_rate=rate, stuck_rates=stuck, disabled_stuck=off)
