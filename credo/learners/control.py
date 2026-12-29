"""Use posterior mass, VAE agreement and observed dynamics to apportion the classifiers' roles."""

import numpy as np
from . import posterior, jitter, transient
from credo.proposals.repair import med
from .consensus import judges


def pool(a, b=None, mix=0.5):
    if b is None:
        return a
    return {
        k: (1 - mix) * a[k].astype(np.float32) + mix * b[k].astype(np.float32) for k in ("delta", "prob")
    }


def opinion(ev, net):
    if hasattr(ev, "opinion"):
        return ev.opinion
    prob, kind, d, valid, conf = posterior.features(ev, net)
    x = ev.x
    active = valid & (prob > 0.75) & (abs(d) >= 0.2)
    support = (ev.gb - x) * d > 0.25 * d**2 * ev.s
    ramp = active & (kind == 3)
    amp = np.sqrt(np.mean(np.where(ramp, d, 0.0) ** 2))
    fraction = np.mean(ramp & support)
    broad = np.mean(np.mean(ramp, axis=0) > 0.004)
    quick = np.percentile(med(abs(np.diff(x, axis=0))) / ev.s, 75) > 0.04
    plant = transient.industrial(ev)
    flat = np.mean(ev.stair) > 0.40
    ev.opinion = amp, fraction, broad, quick, plant, flat
    return ev.opinion


def operate(
    ev,
    y,
    f,
    mode,
    net,
    confidence=0.72,
    fraction=0.85,
    check=0.40,
    shared=0.25,
    focus=False,
    dynamic=True,
    extra=False,
    noise=True,
    base_only=False,
    verify=False,
    ramp_min=0.27,
    adaptive=True,
    missed=False,
):
    amp, support, breadth, fast, plant, stair = opinion(ev, net)
    log = dict(energy=float(amp), support=float(support), spread=float(breadth))
    # Broad evidence for a ramp must include both a high probability of drift
    # and substantial expected correction, not just sparse large residuals.
    strong = amp > ramp_min and support > 0.014 and breadth > 0.50
    if mode == "q1":
        if strong:
            log["ramp"] = posterior.weight(
                ev, y, f, net, "missing", kinds=[3], limit=confidence, fraction=fraction
            )
        elif noise and jitter.widespread(ev):
            log["noise"] = posterior.weight(
                ev, y, f, net, "missing", kinds=[4], limit=confidence, fraction=fraction
            )
        elif verify and fast and np.mean((ev.x != y) & np.isfinite(ev.x)) > 0.015:
            log["verify"] = posterior.weight(ev, y, f, net, "verify", limit=0.75, fraction=check)
        return log
    if plant:
        log["ramp"] = posterior.weight(
            ev, y, f, net, "missing", kinds=[3], limit=confidence, fraction=fraction
        )
        return log
    if check:
        # A large edit footprint with weak support for level or trend faults
        # calls for a second review, particularly in intermittent signals.
        prob, kind, d, valid, conf = posterior.features(ev, net)
        count = np.mean((y != ev.x) & valid)
        density = np.mean(valid & (prob > 0.75) & (abs(d) > 0.2) & ((kind == 3) | (kind == 2)))
        w = check
        if dynamic:
            w *= np.clip((count - 1.9 * density) / max(0.001, count), 0.0, 1.0)
        if w > 0.03:
            log["review"] = posterior.weight(ev, y, f, net, "verify", limit=0.75, fraction=w)
    if base_only:
        return log
    if not fast and not stair:
        # In low-innovation continuous signals, require a matching displacement
        # from the original block VAE.
        log["slow"] = posterior.weight(
            ev,
            y,
            f,
            net,
            "missing" if missed else "apply",
            kinds=[2, 3, 6] if focus else None,
            limit=max(0.72, confidence),
            fraction=fraction,
            minview=shared,
        )
    else:
        kinds = [2, 3] if focus else [1, 2, 3, 4, 5, 6]
        if adaptive and fast and amp < 0.11:
            kinds = [1, 2]
        log["active"] = posterior.weight(
            ev, y, f, net, "missing", kinds=kinds, limit=confidence, fraction=fraction
        )
        if extra and fast:
            log["supported"] = posterior.weight(
                ev,
                y,
                f,
                net,
                "blend",
                kinds=[2, 3],
                limit=0.76,
                fraction=0.48,
                minview=0.5,
            )
    return log
