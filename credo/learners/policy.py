"""Shared signal-dependent continuation of the CREDO evidence chain."""

import numpy as np
from . import route, risk, jitter


def background(ev):
    if route.profile(ev)["plant"]:
        return "plant"
    if route.profile(ev)["rapid"]:
        return "rapid"
    if route.profile(ev)["moving"]:
        return "active"
    if np.mean(ev.stair) > 0.4:
        return "steps"
    return "slow"


def initial(ev, y, f, mode, masked, trajectories=None, bank=None, flat=1.0, impute=True):
    motion = background(ev)
    if motion in ("rapid", "active") and flat and trajectories is not None:
        masked = dict(masked, flat=(1.0 - flat) * masked["flat"] + flat * trajectories["flat"])
    early = route.early(ev, y, f, mode, masked, bank=bank)
    if impute and trajectories is not None and motion in ("active", "steps"):
        hole = ~np.isfinite(ev.x)
        if np.any(hole):
            frac = 0.70 if motion == "steps" else 0.45
            y[hole] += frac * (trajectories["missing"][hole] - y[hole])
    return early, masked


def decide(ev, y, f, mode, masked, net, strategy="select", params=None):
    if params is None:
        params = {}
    active = background(ev)
    start = y.copy()
    result = route.refine(ev, y, f, mode, masked, net, **params)
    if strategy == "none":
        return result
    if strategy == "firm":
        options = dict(threshold=0.64)
    elif strategy == "min":
        options = dict(threshold=0.50, lower=0.40)
    elif strategy == "simple":
        options = dict(threshold=0.4)
    elif strategy == "typical":
        options = dict(threshold=0.55, lower=0.30)
    elif active == "plant":
        options = dict(raw=2.0, threshold=0.1)
    elif active == "steps":
        options = dict(threshold=0.52, lower=0.36)
    elif active == "slow":
        options = dict(threshold=0.16, lower=0.4)
    elif active == "active":
        options = dict(threshold=0.62 if mode == "fwide" else 0.44)
    elif mode == "fwide":
        options = dict(threshold=0.56, lower=0.36)
    else:
        options = dict(threshold=0.32, conf=1.0)
    inp = risk.support(ev, y, start, masked, net)
    result["review_new"] = risk.check(ev, y, f, inp, **options)
    return result
