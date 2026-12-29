"""Adaptive decisions after the v9 proposals."""

import numpy as np
from . import slopes
from credo.proposals.repair import spread
from credo.learners.consensus import judges


def branch(meta):
    info = meta["repairs"]
    motion = info.get("dynamics")
    if motion is None:
        return "prior"
    if info.get("timing", {}).get("events", 0):
        return "clock"
    if "noise" in info or motion == "plant":
        return "prior"
    ps = info["posterior"]
    if motion in ("rapid", "steps"):
        if meta["mode"] == "fwide" or (ps["energy"] > 0.125 and ps["support"] > 0.009):
            return "coupled"
    if motion == "active" and meta["mode"] == "fwide":
        return "intermittent"
    return "prior"


def drift(
    x,
    s,
    base,
    prob,
    bank,
    alpha=0.92,
    low=0.42,
    upper=0.29,
    lower=0.135,
    method="mix",
    extra=0,
):
    tab = slopes.signals(
        x,
        base,
        s,
        bank,
        prob,
        stationary=0.0,
        cut=2.5,
        accuracy=0.001,
        level=0.004,
        trials=4,
        width=9,
        radius=45,
        fraction=0.23,
        pause=0.07,
    )
    core = (abs(tab[:, 3]) < 0.46) & (tab[:, 4] > 0.22) & (tab[:, 5] > 0.26) & (tab[:, 6] >= 3)
    out = base.copy()
    n = int(core.sum())
    if n < 8:
        return out, dict(support=n, confidence=0.0)
    # Repeated parallel slopes accompanied by a high ramp posterior are often
    # genuine observations plus drift. In that case trust the preceding inversion.
    rate = float(tab[core, 12].mean())
    turn = float(np.clip((upper - rate) / (upper - lower), 0.0, 1.0))
    w = low + (alpha - low) * turn
    active = np.zeros_like(x, bool)
    for row in tab:
        c, a, b = map(int, row[:3])
        if row[4] < extra:
            continue
        modes = slopes.waveforms(x, base, s, bank, c, a, b)
        chosen = modes[method]
        if np.mean(abs(chosen - x[a:b, c])) * w < 0.2 * s[c]:
            continue
        out[a:b, c] = base[a:b, c] + w * (chosen - base[a:b, c])
        active[a:b, c] = True
    return out, dict(
        support=n,
        confidence=turn,
        modified=int(active.sum()),
        ramp=rate,
        weight=float(w),
    )


def refine(
    ev,
    base,
    meta,
    proposals,
    upper=0.45,
    steady=0.66,
    amount=0.55,
    new=0.44,
    reverse=0.0,
    prior=0.45,
    check=0.0,
    level=0,
    lean=0.0,
):
    x, s = ev.x, ev.s
    key = branch(meta)
    if key not in ("intermittent", "coupled"):
        return base, {}
    intermittent = key == "intermittent"
    mix = proposals
    if not hasattr(ev, "views"):
        prob, delta = mix["prob"], mix["delta"]
        confidence = 1.0 - prob[:, :, 0].astype("f")
        correct = prob[:, :, 1:].argmax(2) + 1
        strength = prob[:, :, 1:].max(2)
        direction = x + delta * s
        ev.views = confidence, correct, strength, direction, delta
    confidence, kind, strength, direction, delta = ev.views
    changed = np.isfinite(x) & (base != x)
    clean = np.isfinite(x) & ~changed
    projected = base.copy()
    if intermittent:
        selected = (confidence > steady) & (abs(delta) >= 0.2)
        # Prefer the second view on a previously uncorrected level or slope.
        choose = selected & clean & ((kind == 2) | (kind == 3) | (kind == 5))
        update = changed & selected & (kind == 3) & (abs(delta) >= 0.4)
        if level == 1:
            choose = selected & clean
        if level == 2:
            choose = selected & clean & (kind != 4)
            update = selected & changed
        if level == 3:
            choose = selected & clean & ((kind == 2) | (kind == 3))
            update = selected & changed
        selected = choose | update
        w = np.where(choose, new, lean)
    else:
        selected = (confidence >= upper) & np.isfinite(x) & ((abs(delta) >= 0.20) | changed)
        w = np.where(changed, amount, new)
        if level == 4:
            selected &= kind != 4
        if reverse:
            projected[(confidence < 0.1) & changed] += (
                x[(confidence < 0.1) & changed] - base[(confidence < 0.1) & changed]
            ) * reverse
    if check:
        if not hasattr(ev, "attest"):
            ev.attest = judges(ev)
        ts, vlm = ev.attest
        external = (ts < 0.45) | (vlm > 0)
        coherent = (ev.gb - x) * delta > 0.12 * s * delta**2
        agree = (direction - base) * (x - base) < 0
        w = w * np.where(external | coherent | agree, 1.0, 1.0 - check)
    projected[selected] += w[selected] * (direction[selected] - base[selected])
    # Respect the substantive-change rule when activating a new observation.
    small = clean & (abs(projected - x) < 0.2 * s)
    projected[small] = base[small]
    return projected, dict(
        accepted=int(np.sum(projected != base)),
        new=int(np.sum(clean & (projected != base))),
    )


def review(ev, y, meta, proposals, mask, prob=None, config=None):
    cfg = config or {}
    key = branch(meta)
    base = y
    stats = {}
    if key == "intermittent" and cfg.get("parallel", True):
        if not hasattr(ev, "patch_bank"):
            ev.patch_bank = {}
        opt = cfg.get("patch", {})
        spec = tuple(sorted(opt.items()))
        if spec not in ev.patch_bank:
            ev.patch_bank[spec] = drift(ev.x, ev.s, y, prob, mask, **opt)
        base, d = ev.patch_bank[spec]
        stats["drift"] = d
        if d["confidence"] > 0.67:
            return base, stats
    if cfg.get("state", True):
        base, info = refine(ev, base, meta, proposals, **cfg.get("refine", {}))
        stats["extra"] = info
    return base, stats
