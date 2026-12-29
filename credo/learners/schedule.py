"""Compute only the fitted evidence used by a series, before its final inference."""

import numpy as np
from types import SimpleNamespace
from . import policy, jitter
from credo.proposals.repair import spread


def needed(x, mode, parameters):
    obs = np.isfinite(x)
    repeated = np.sum(np.diff(x, axis=0) == 0, axis=0)
    pair = (obs[1:] & obs[:-1]).sum(0)
    ev = SimpleNamespace(
        x=x,
        s=spread(x),
        m=np.nanmedian(x, axis=0),
        stair=repeated >= 0.30 * np.maximum(1, pair),
    )
    dynamics = policy.background(ev)
    names = ["mvae", "temporal", "temporal2", "local"]
    if dynamics in ("steps", "active", "rapid"):
        names += ["traj", "traj2"]
    if dynamics == "rapid":
        names += ["context", "context2"]
    if parameters.get("noise") and mode == "q1" and jitter.widespread(ev):
        names += ["noise2"]
    return names
