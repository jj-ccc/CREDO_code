"""Score one restored matrix with the measurement conventions of the main table."""

import argparse
import json
from pathlib import Path
import numpy as np
from .data.generate import load_clean


def interpolate(x):
    y = np.array(x, dtype=float, copy=True)
    i = np.arange(len(y))
    for v in y.T:
        finite = np.isfinite(v)
        if finite.any() and not finite.all():
            v[~finite] = np.interp(i[~finite], i[finite], v[finite])
    return y


def center_ecg(x):
    """Remove each two-minute block mean per lead over minutes 5 through 25."""
    z = x[108000:540000].astype(float).reshape(10, 43200, -1)
    return (z - z.mean(1, keepdims=True)).reshape(432000, -1)


def score(track, clean, observed, restored, fam=None, flags=None):
    """Measure errors in raw units (A) or clean-channel MAD units (B and C).

    fam labels synthetic faults with nonnegative IDs. flags is the cleaner's
    edit mask. Detection excludes gaps and finite corruptions at or below
    0.05 scale units. RMSE includes those positions. FMR and FMR_005 are
    percentages on clean positions, while F1 is a fraction.
    """
    if track == "C":
        clean, observed, restored = map(center_ecg, (clean, observed, restored))
        if flags is not None:
            flags = flags[108000:540000]
        fam = np.broadcast_to(
            np.where(np.arange(len(clean)) // 43200 % 2 == 0, 8, -1)[:, None], clean.shape
        )
    mad = 1.4826 * np.median(np.abs(clean - np.median(clean, axis=0)), axis=0)
    if track == "A":
        mad = np.ones_like(mad)
        keep = np.ones(len(mad), bool)
    else:
        keep = (mad > 0) & (mad >= 0.1 * clean.std(0))
    g = clean[:, keep]
    s = mad[keep]
    x = observed[:, keep]
    y = restored[:, keep]
    e = (y - g) / s
    raw = (interpolate(x) - g) / s
    rmse = float(np.sqrt(np.mean(e**2)))
    baseline = float(np.sqrt(np.mean(raw**2)))
    ans = dict(RMSE=rmse, R0=baseline, channels=int(keep.sum()))
    if fam is not None:
        normal = fam[:, keep] < 0
        pos = (~normal) & np.isfinite(x) & (abs(raw) > 0.05)
        changed = abs(e - raw) > 0.05 if flags is None else flags[:, keep].astype(bool)
        changed &= pos | normal
        ans.update(
            FMR=float(100 * np.mean(abs(y - g)[normal] > 1e-8)),
            FMR_005=float(100 * np.mean(abs(e[normal]) > 0.05)),
            F1=float(2 * (changed & pos).sum() / max(1, changed.sum() + pos.sum())),
        )
    return ans


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--track", choices=["A", "B", "C"], required=True)
    for key in ("clean", "observed", "restored", "fam", "flags"):
        p.add_argument("--" + key, required=key in ("clean", "observed", "restored"), type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            score(
                args.track,
                load_clean(args.clean),
                np.load(args.observed),
                np.load(args.restored),
                np.load(args.fam) if args.fam else None,
                np.load(args.flags) if args.flags else None,
            ),
            indent=2,
        )
    )
