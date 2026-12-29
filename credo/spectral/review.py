"""Estimate support for reverting a proposed change from local conditional precision."""

from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter1d
from credo.learners.spectrum import Field
from credo.proposals.repair import Evidence
from credo.learners.consensus import judges


def eligible(info):
    return info["strategy"] in ("coupled", "intermittent")


def evidence(x, y, art, lengths=(1, 11, 41)):
    ev = Evidence(x, Path(art))
    loc = np.where(np.isfinite(x) & (x != y))
    t, c = loc
    if not len(t):
        return dict(t=t, c=c)
    s = ev.s
    center = np.median(y, axis=0)
    z = np.clip((y - center) / s, -10.0, 10.0).astype("f")
    d = np.zeros_like(z)
    d[loc] = z[loc] - np.clip((x[loc] - center[c]) / s[c], -10.0, 10.0)
    size = (y[loc] - x[loc]) / s[c]
    ts, vl = judges(ev)
    gb = (ev.gb[loc] - x[loc]) / s[c]
    old = np.clip(gb * size / np.maximum(0.04, size**2), -1.0, 1.0)
    values = dict(t=t, c=c, size=size, j3=ts[loc], a6=vl[loc], old=np.nan_to_num(old))
    for span, reg in [(64, 0.14), (256, 0.075)]:
        model = Field(z, win=span, reg=reg)
        a = d * model.action(z)
        b = d * model.action(d)
        b = np.maximum(abs(b), 0.08 * (d * d) * model.diag[None, :])
        for length in lengths:

            def sample(v):
                if length == 1:
                    return v[loc]
                return uniform_filter1d(v.astype(float), length, axis=0, mode="constant")[loc]

            num = sample(a)
            den = sample(b)
            values[f"q{span}_{length}"] = (num / np.maximum(den, 1.0e-8)).clip(-2.0, 2.0).astype("f")
    return values


def disagreement(bank, unit, agents):
    def q(w):
        return (bank["q64_" + str(w)] + bank["q256_" + str(w)]) * 0.5

    if unit == "block":
        risk = 0.65 * q(11) + 0.35 * q(41)
    elif unit == "local":
        risk = 0.6 * q(1) + 0.4 * q(11)
    elif unit == "both":
        risk = 0.4 * q(1) + 0.35 * q(11) + 0.25 * q(41)
    else:
        risk = q(int(unit))
    vote = 0.28 * bank["old"] + 0.18 * (bank["j3"] < 0.2) + 0.24 * bank["a6"]
    return risk - agents * vote


def weight(bank, score, cut, power):
    size = abs(bank["size"])
    cut = cut + 0.12 * np.maximum(0.0, np.log(np.maximum(0.1, size)))
    if power == 0:
        return (score <= cut).astype(float)
    reduction = np.minimum(1.0, power * np.maximum(0.0, score - cut))
    retain = 1.0 - reduction
    return np.where((reduction > 0.0) & (size * retain < 0.20), 0.0, retain)
