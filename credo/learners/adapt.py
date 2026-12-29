"""CREDO adaptive continuation after the frozen v8 decisions."""

import numpy as np
from . import activity, consensus, impute, jitter, plateau, rows


def refine(ev, y, flags, mode, masked, opts=None, fill_data=None):
    if opts is None:
        opts = {}
    log = {}
    if mode == "rowonly":
        log["row"] = rows.proposal(ev, y, flags, spectral=0.8, gain=2.0, cluster=0.46, coherent=0.165)
        if log["row"] and np.median(ev.rowstats[2]) <= 0.022:
            log["variance_bridge"] = activity.refine(
                ev,
                y,
                np.any(y != ev.x, axis=1),
                power=1.0,
                bursts=16.0,
                trust=1.0,
                weight=1.0,
            )
        return log
    x = ev.x
    mobility = np.nanmedian(abs(np.diff(x, axis=0)), axis=0) / ev.s
    fast = np.percentile(mobility, 75) > 0.04
    if mode == "fwide" and fast:
        log["review"] = consensus.review(ev, y, flags, masked, block=1.0)
    if fast:
        log["plateau"] = plateau.review(
            ev,
            y,
            flags,
            masked,
            smart=True,
            mode="blend",
            prior=0.58,
            require=0.58,
            weight=0.9,
            share=0.004,
            valid=0.5,
        )
    if mode == "q1" and jitter.widespread(ev):
        config = dict(method="point", width=19, ratio=1.65, min_active=0.82, mix=0.45)
        if not fast:
            config = dict(width=13, ratio=1.85, mix=0.84, minimum=0.0)
        log["jitter"] = jitter.denoise(ev, y, flags, masked, **config)
    if np.isnan(x).any() and np.percentile(mobility, 75) > 0.005:
        log["fill"] = impute.review(ev, y, flags, data=fill_data, method="regress")
    return log
