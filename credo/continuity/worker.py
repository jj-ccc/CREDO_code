"""Row-conditioned continuation of v11. No source name, rate, or labels are inputs."""

from pathlib import Path
import sys, json
import numpy as np


from credo.continuity import continuity, variance
from credo.learners.spectrum import linear


def pathway(x, base):
    mask = np.any(x != base, axis=1)
    if mask.sum() < 32 or (~mask).sum() < 256 or not np.isfinite(x).all():
        return "preserve", None
    profile = continuity.profile(x, base)
    return continuity.motion(profile[2]), profile


def combine(x, base, opts, paths):
    regime, profile = pathway(x, base)
    log = dict(dynamics=regime)
    if regime == "preserve":
        return base, log
    w = profile[0]
    if regime == "slow":
        mask = variance.consensus(x, profile, **opts["common"])
        log.update(added=int((mask & ~w).sum()), removed=int((w & ~mask).sum()))
        return (variance.predict(x, mask) if not np.array_equal(w, mask) else base), log
    if regime == "busy":
        mask = w
    else:
        mask = continuity.detect(profile, 0.035, 0.50 if regime == "idle" else 0.30, 0.60)
    cfg = opts["aggregate"][regime]
    pool = []
    for tag in cfg["names"]:
        with np.load(paths[tag]) as bank:
            if not np.array_equal(bank["t"], np.flatnonzero(mask)):
                raise ValueError("Different rows in gap estimate")
            pool.append(bank["pred"])
    y = x.copy()
    anchor = base[mask]
    if regime == "idle":
        anchor = linear(np.where(mask[:, None], np.nan, x))[mask]
    if pool:
        estimate = np.mean(pool, axis=0)
        if "limit" in cfg:
            # Shrink uncertain, high-amplitude forecasts toward linear interpolation.
            velocity = np.diff(x, axis=0)[~(mask[1:] | mask[:-1])]
            width = np.maximum(
                np.quantile(abs(velocity), 0.95, axis=0),
                0.001 * np.std(x[~mask], axis=0),
            )
            limit = cfg["limit"] * width
            estimate = anchor + np.clip(estimate - anchor, -limit, limit)
        y[mask] = anchor + cfg["weight"] * (estimate - anchor)
    else:
        y[mask] = anchor
    log.update(
        added=int((mask & ~w).sum()),
        removed=int((w & ~mask).sum()),
        models=cfg["names"],
    )
    return y, log


def main(work):
    p = json.loads((work / "config.json").read_text())["params"]
    parent = Path(p["parent"])
    base = np.load(parent / "repaired.npy")
    flags = np.load(parent / "flags.npy")
    y = base
    log = {"strategy": "inherit"}
    if p["mode"] == "rowonly":
        x = np.load(work / "dirty.npy")
        y, log = combine(x, base, p["options"], p["proposals"])
        changes = base != y
        flags[changes] = x[changes] != y[changes]
        log["strategy"] = "row"
    np.save(work / "repaired.npy", y)
    np.save(work / "flags.npy", flags)
    record = dict(
        version="v12",
        mode=p["mode"],
        repairs=log,
        changed_vs_parent=int((base != y).sum()),
    )
    (work / "meta.json").write_text(json.dumps(record))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
