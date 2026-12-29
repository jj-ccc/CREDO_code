"""Allocate the VAE, VLM and time-series model evidence by measured signal dynamics."""

import numpy as np
from credo.proposals.repair import med
from . import adapt, transient, fuse, tail, control, jitter, posterior


def profile(ev):
    if not hasattr(ev, "dynamics"):
        motion = med(abs(np.diff(ev.x, axis=0))) / ev.s
        ev.dynamics = dict(
            moving=bool(np.quantile(motion, 0.75) > 0.04),
            rapid=bool(np.median(motion) > 0.16),
            plant=bool(transient.industrial(ev)),
        )
    return ev.dynamics


def early(ev, y, f, mode, masked, bank=None):
    info = adapt.refine(ev, y, f, mode, masked, fill_data=bank)
    if mode != "rowonly" and transient.industrial(ev):
        info["transition"] = transient.operate(ev, y, f, masked, peak=13.0, side=3.0, dyn=0.16)
    return info


def refine(
    ev,
    y,
    f,
    mode,
    masked,
    net,
    tail_enabled=True,
    spikes=True,
    weight=0.45,
    augment=True,
    threshold=0.61,
    review=0.68,
    change=0.5,
    shift=0.34,
    quiet=False,
):
    profile0 = profile(ev)
    fast = profile0["moving"]
    high = profile0["rapid"]
    wide = mode == "fwide"
    noise = not wide and jitter.widespread(ev)
    params = dict(
        composite=True,
        aug=augment,
        cut=threshold if fast and not high else 0.72,
        back=change if wide else 0.0,
        agreement=0.25 if high else 0.0,
        review=review,
        relax=shift if wide else 0.0,
        quiet=quiet,
    )
    log = fuse.act(ev, y, f, mode, net, **params)
    if not fast:
        return log
    amp = log["energy"]
    if high:
        if spikes and wide and amp > 0.115:
            log["spike"] = tail.impulse(
                ev, y, f, masked, threshold=2.0, amp=0.7, similar=0.8, minview=0.30
            )
    elif tail_enabled:
        # An actuator may dwell at its lower state. Treat a negative departure
        # as stronger evidence than an ordinary maximum of the same magnitude.
        if wide:
            log["bounds"] = tail.operate(
                ev,
                y,
                f,
                masked,
                indirect=amp < 0.23,
                strength=0.55,
                area=0.08,
                radius=11,
                flat=weight if amp > 0.28 else 0.0,
            )
        elif noise:
            log["floor"] = tail.operate(ev, y, f, masked, alpha=0.0)
        elif "drift" not in log and log["count"] > 0.025:
            log["holds"] = tail.operate(ev, y, f, masked, apply=False, flat=weight)
    return log
