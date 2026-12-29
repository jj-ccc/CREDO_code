"""Use the observed dynamics and the upstream agent votes to allocate follow-up fits."""

import numpy as np
from . import review, cycle


def plan(x, meta, opts):
    strategy = review.branch(meta)
    motion = meta["repairs"].get("dynamics")
    names = []
    if strategy in ("intermittent", "coupled"):
        names.extend(("joint", "innovation", "state", "state2"))
    if strategy != "clock" and np.any(~np.isfinite(x)):
        names.extend(opts.get("bridges", {}).get(motion, []))
        if motion == "active" and len(cycle.channels(x)):
            names.extend(opts.get("cyclic", []))
    return names
