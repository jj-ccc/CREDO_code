"""Re-evaluate observed corrections with VAE views, VLM votes and Chronos-2 evidence."""

import numpy as np
import pickle
from scipy.ndimage import uniform_filter1d
from credo.proposals.repair import runs


def judges(ev):
    if not hasattr(ev, "judges"):
        with np.load(ev.art / "v6_judges.npz") as j:
            ts = np.nan_to_num(j["lfdr_J3"], nan=1.0)
        vlm = np.zeros_like(ts)
        # A6 is the frozen VLM service's accepted segment-level attribution record.
        path = ev.art / "a6_judged.pkl"
        if path.exists():
            with path.open("rb") as f:
                for r in pickle.load(f):
                    vlm[r["s"] : r["e"], r["c"]] += {"keep": -1, "corrected": 1}.get(r["decision"], 0)
        ev.judges = (ts, vlm.clip(-1, 1))
    return ev.judges


def review(
    ev,
    y,
    flags,
    masked,
    floor=0.2,
    slope=1.0,
    width=19,
    block=0.5,
    local=0.0,
    direct=0.7,
    mobility=0.04,
    scale=0.0,
    peer=0.0,
    gate=0.3,
):
    x = ev.x
    touched = np.isfinite(x) & (x != y)
    if not touched.any():
        return 0
    if not hasattr(ev, "mob"):
        ev.mob = np.nanmedian(abs(np.diff(x, axis=0)), axis=0) / ev.s
    if np.nanpercentile(ev.mob, 75) < mobility:
        return 0
    ts, vlm = judges(ev)

    def smooth(v):
        return uniform_filter1d(v, width, mode="constant")

    count = 0
    for c in np.flatnonzero(touched.any(0)):
        edit = touched[:, c]
        s = ev.s[c]
        if ev.mob[c] < scale:
            continue
        # Estimate how much of a proposed displacement is supported by held-out measurements.
        v = np.where(edit, x[:, c], 0.0)
        d = np.where(edit, (y[:, c] - v) / s, 0.0)
        den = d * d
        mass = smooth(den)

        def alpha(p):
            u = np.where(edit, (p[:, c] - v) / s, 0.0)
            dot = (u * d).clip(-2 * den, 2 * den)
            return (1 - direct) * smooth(dot) / np.maximum(1.0e-7, mass) + direct * dot / np.maximum(
                1.0e-7, den
            )

        a = alpha(ev.gb)
        b = 0.5 * (alpha(masked["block"]) + alpha(masked["long"]))
        vote = (1 - block) * a + block * b
        if local:
            vote = (1 - local) * vote + local * 0.5 * (alpha(ev.gl) + alpha(masked["point"]))
        if peer:
            vote = (1 - peer) * vote + peer * alpha(masked["repair"])
        confident = ts[:, c] < 0.1
        vscore = vote + 0.4 * vlm[:, c] + 0.2 * confident
        w = np.clip((vscore - gate) * slope + 0.5, floor, 1.0)
        w = np.where(edit, w, 1.0)
        remaining = w * d
        # Keep full corrections to known missing values. Apply the substantial-change
        # threshold to the edited series, not to a difference of two proposals.
        starts = np.flatnonzero(np.diff(np.r_[False, edit, False].astype(np.int8)) > 0)
        ends = np.flatnonzero(np.diff(np.r_[False, edit, False].astype(np.int8)) < 0)
        values = np.cumsum(np.r_[0.0, abs(remaining)])
        small = values[ends] - values[starts] < 0.20 * (ends - starts)
        revoke = np.zeros(len(x) + 1, dtype=int)
        revoke[starts[small]] += 1
        revoke[ends[small]] -= 1
        w[np.cumsum(revoke)[:-1] > 0] = 0.0
        idx = edit & (w != 1)
        y[idx, c] = v[idx] + s * w[idx] * d[idx]
        flags[w == 0, c] = False
        count += int(idx.sum())
    return count
