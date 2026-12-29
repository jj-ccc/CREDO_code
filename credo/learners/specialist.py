"""A short receptive field provides an independent critique of the long-window VAE.

The posterior is never consulted in isolation to select a clock correction.
"""

import numpy as np
from copy import copy
from . import posterior, policy


def isolated(ev, net):
    local = copy(ev)
    if hasattr(local, "posterior"):
        del local.posterior
    posterior.features(local, net)
    return local


def review(
    ev,
    y,
    f,
    mode,
    net,
    info,
    early,
    verify=0.4,
    level=0.78,
    conf=0.8,
    corroborate=0.35,
    step=True,
    restore=True,
    active="apply",
    shrink=False,
    quiet=True,
    noise=0.85,
    flat=0.65,
    min_amp=0.0,
    extra=False,
):
    state = policy.background(ev)
    p = info
    amp = p["energy"]
    low = p["count"]
    log = {}

    def act(key, style, types, cut, w, view=0.0):
        if w <= 0.0:
            return
        log[key] = posterior.weight(
            ev, y, f, net, style, kinds=types, limit=cut, fraction=w, minview=view
        )

    def critique(w):
        act("verify", "verify", None, 0.75, w)

    if mode == "q1":
        if "noise" in p:
            act("noise", "missing", [4], 0.65, noise)
        elif "drift" in p:
            if state == "steps":
                act("drift", "missing", [3], 0.65, level)
            if state == "rapid" and extra:
                act("blend", "blend", [3], 0.78, 0.6)
        elif early.get("plateau", 0) > 0 and low > 0.025:
            act("stuck", "missing", [5], 0.73, flat)
        elif quiet and state == "steps" and amp > 0.14 and p["level"] > 0.004:
            act("ramp", "missing", [2, 3, 5, 6], conf, level, corroborate)
        elif quiet and state == "rapid" and amp > 0.17 and low > 0.012:
            critique(verify)
        return log
    if state == "plant":
        if amp > 0.19 or p["support"] > 0.006:
            act(
                "transitions",
                "missing",
                [2, 3, 4, 5] if step else [3],
                conf,
                level,
                corroborate,
            )
    elif state == "slow":
        critique(verify)
        if extra:
            act("edges", "missing", [2, 3, 6], 0.87, level, max(0.5, corroborate))
    elif state == "steps":
        critique(verify)
        if step:
            act("context", "missing", [3, 5, 6], 0.75, level)
            if p["level"] > 0.026 or extra:
                act("levels", "missing", [2], conf, level, corroborate)
    elif state == "rapid":
        if early.get("plateau", 0) > 0:
            act("stuck", "missing", [5], conf, flat)
        if amp > 0.135:
            act("noise", "missing", [4], 0.78, noise)
    else:
        # Require a panel-wide displacement episode before level or ramp correction.
        concentrated = amp < 0.09 and p["level"] > 0.003
        broad = amp > 0.21 or p["rate"] > 0.015
        if shrink or not (broad or concentrated):
            critique(verify)
        if broad or concentrated:
            if restore:
                act("direct", active, None if step else [2, 3, 6], conf, level, min_amp)
            if extra:
                act("residue", "missing", [1, 6], 0.65, 0.55, 0.25)
    return log
