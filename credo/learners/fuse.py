"""A cross-fitted fault posterior for proposing edits or discounting old repairs."""

import numpy as np
from . import control, jitter, posterior
from credo.proposals.repair import med


def act(
    ev,
    y,
    f,
    mode,
    net,
    review=0.68,
    cut=0.72,
    ratio=0.80,
    limit=0.26,
    push=0.24,
    agreement=0.0,
    quiet=False,
    aug=False,
    relax=0.0,
    back=0.0,
    composite=False,
):
    amp, support, breadth, quick, plant, stair = control.opinion(ev, net)
    x = ev.x
    prob, kind, d, valid, conf = posterior.features(ev, net)
    active = valid & (y != x)
    high = np.median(med(abs(np.diff(x, axis=0))) / ev.s) > 0.16
    sparse = np.mean(active)
    level = valid & (kind == 2) & (prob > 0.75) & (abs(d) > 0.2)
    mass = float(level.mean())
    density = np.mean(valid & (prob > 0.75) & (abs(d) > 0.2) & ((kind == 3) | (kind == 2)))
    log = dict(
        energy=float(amp),
        support=float(support),
        spread=float(breadth),
        level=mass,
        count=float(sparse),
        rate=float(density),
        rapid=bool(high),
    )

    def apply(name, kinds, weight=ratio, thr=cut, style="missing", view=0.0):
        log[name] = posterior.weight(
            ev, y, f, net, style, kinds=kinds, limit=thr, fraction=weight, minview=view
        )

    if mode == "q1":
        if amp > limit and support > 0.014 and breadth > 0.50:
            apply("drift", [3], 0.86, 0.83 if high else cut)
        elif jitter.widespread(ev) and not plant:
            apply("noise", [4], 0.97, 0.58)
        elif quiet and high and amp > 0.19 and mass > 0.035 and support > 0.012 and breadth > 0.55:
            apply("tentative", [3], 0.62, 0.86, "missing", agreement)
        if back and high and sparse > 0.015:
            apply("discount", None, back, 0.75, "verify")
        return log
    if plant:
        if amp > 0.10 or support > 0.006:
            apply("plant", [3], 0.95)
        return log
    if not quick:
        if review and not stair:
            apply("review", None, review * 0.60, 0.75, "verify")
        if stair:
            apply("slow", None, 0.76)
        else:
            apply("close", [2, 3, 6], 0.76, cut, "apply", 0.25)
        return log
    if high:
        if back:
            apply("discount", None, back, 0.75, "verify")
        apply("steep", [3], ratio, cut, "missing", agreement)
        if relax:
            apply("level", [2], relax, 0.82, "missing", max(0.25, agreement))
    else:
        # When the model sees very few sustained shifts, broad edits warrant review
        # only with separate evidence that the signal contains composite activity.
        reliability = np.clip(1.0 - 1.6 * density / max(0.001, sparse), 0.0, 1.0)
        if amp > 0.105 and (mass > 0.004 or (composite and (mass > 0.0026 or amp > 0.29))):
            if review:
                apply("review", None, review * reliability, 0.75, "verify")
            apply("restore", [1, 2, 3, 4, 5, 6], ratio, cut, "missing", agreement)
            if aug:
                apply("refine", [2, 3], 0.48, 0.76, "blend", 0.5)
        elif amp > 0.11 and support > 0.003:
            apply("limited", [3], push, 0.90, "missing", max(agreement, 0.35))
    return log
