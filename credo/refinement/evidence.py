"""Interval-level expert evidence and slow spectral support for individual edits."""

import numpy as np
from pathlib import Path
from scipy.ndimage import uniform_filter1d
from credo.spectral import review
from credo.proposals.repair import Evidence
from credo.learners.consensus import judges


def features(x, y, art, bank=None):
    if bank is None:
        bank = review.evidence(x, y, art, (321,))
    t, c = bank["t"], bank["c"]
    if not len(t):
        return {}
    ev = Evidence(x, Path(art))
    d = bank["size"]
    ts, vl = judges(ev)
    spec = review.disagreement(bank, "321", 0)
    loc = (ev.gl[t, c] - x[t, c]) / ev.s[c]
    local = np.clip(np.nan_to_num(loc * d) / np.maximum(0.04, d * d), -1, 1)

    def pool(v, n):
        return uniform_filter1d(v.astype(float), n, axis=0, mode="constant")[t, c]

    return dict(
        t=t,
        c=c,
        d=d,
        spec=spec,
        vae=bank["old"],
        local=local,
        vl=bank["a6"],
        ts=np.nan_to_num(bank["j3"], nan=1),
        tswin=pool(ts < 0.2, 21),
        vlwin=pool(vl, 21),
        density=pool(np.isfinite(x) & (x != y), 21),
    )


def neutral(q):
    size = abs(q["d"])
    risk = q["spec"] + 0.1 - 0.12 * np.maximum(0, np.log(np.maximum(0.1, size)))
    base = np.clip(1 - 0.85 * np.maximum(0, risk), 0, 1)
    return np.where((base < 1) & (size * base < 0.2), 0, base)


def weight(q, mask=7, a=0.70, b=0.75, c=0.35, cut=0.90, gate=0.86):
    size = abs(q["d"])
    prior = neutral(q)
    risk = np.clip((gate - prior) * 4, 0, 1)
    # A block reconstruction inconsistent with the proposed move warrants more shrinkage.
    shrink = risk * (q["vae"] < 0.20) * a if mask & 1 else 0.0
    if mask & 2:
        v = q["vl"]
        alarm = v < 0
        shrink = 1 - (1 - shrink) * (1 - b * risk * alarm)
    w = prior * (1 - shrink)
    # Conditional forecast surprise can restore an under-estimated edit of small amplitude.
    if mask & 4:
        w = w + c * (q["ts"] < cut) * np.clip(2.0 - size, 0, 1) * (prior > 0)
    return np.where((w < 1) & (size * w < 0.2), 0, w)
