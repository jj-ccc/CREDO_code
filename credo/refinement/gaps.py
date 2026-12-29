"""Weight temporal and across-channel proposals according to actual peer availability."""

import numpy as np
from credo.learners.spectrum import linear


def bridge(x, y, joint, cyclic, strength=0.2, partial=1.0, sync=2.0):
    # On an incomplete row the joint posterior still sees contemporaneous peers,
    # whereas an entirely empty row must rely on the two temporal directions.
    t, c = np.where(~np.isfinite(x))
    v = y.copy()
    valid = ~np.isin(c, np.asarray(cyclic))
    loc = t[valid], c[valid]
    live = np.mean(np.isfinite(x), axis=1)[loc[0]]
    reliability = np.minimum(1.0, live * 2.0)
    step = y[loc] - joint[loc]
    shift = (1 - reliability) * (sync - 1) - reliability * partial
    estimate = y[loc] + shift * step
    miss = linear(x)[loc]
    v[loc] = estimate + strength * (estimate - miss)
    return v
