"""Combine the proposed repairs in a single policy determined by observed dynamics."""

from . import specialist, policy, transient, interval
import numpy as np


def parameters(state):
    # A disagreement on fast, intermittent channels carries less information
    # than a disagreement on continuous, low-volatility signals.
    if state == "slow":
        return dict(verify=0.55, extra=True)
    if state == "plant":
        return dict(conf=0.65)
    if state == "rapid":
        return dict(level=0.85, flat=0.90, extra=True)
    if state == "steps":
        return dict(level=0.90, verify=0.48)
    return dict(conf=0.63, verify=0.53)


def post(ev, y, f, mode, masked, info, early, local, net, config=None):
    state = policy.background(ev)
    opts = parameters(state)
    opts.update(config or {})
    log = specialist.review(local, y, f, mode, net, info, early, **opts)
    if state == "plant":
        # When large innovations are isolated and neither time window
        # supports drift, suppress edits with no independent evidence.
        prob, kind, delta, obs, conf = local.posterior
        bursts = np.mean((kind == 4) & (prob > 0.7) & (abs(delta) > 0.2) & obs)
        quiet = bool(np.mean(abs(np.diff(ev.x, axis=0) / ev.s) > 1.0) < 0.005)
        if quiet or bursts > 0.0003:
            log["plant_review"] = transient.quiet_review(
                ev,
                y,
                f,
                masked,
                info,
                local,
                threshold=1.2 if quiet else 0.55,
                soft=not quiet,
            )
    return log


def finish_gaps(ev, y, bank=None, portion=0.75):
    gap = ~np.isfinite(ev.x)
    if policy.background(ev) != "rapid" or not gap.any() or portion <= 0:
        return 0
    if not hasattr(ev, "gap_projection"):
        ev.gap_projection = interval.calibrated(ev, bank)
    y[gap] += (ev.gap_projection - y[gap]) * portion
    return int(gap.sum())
