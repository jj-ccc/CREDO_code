"""Adaptive review of changes, transport of pause mass and local time correspondence."""

from pathlib import Path
import sys, json
import numpy as np


from credo.proposals.repair import spread


def review(x, base, paths, info, settings, log):
    source = np.load(paths["prior"])
    s = spread(x)
    y = base.copy()
    conf = info["review"].get("drift", {}).get("confidence", 0.0)
    if conf <= settings["reliable"]:
        i, c = np.where((source == x) & (base != source))
        idx = i, c
        delta = (base[idx] - x[idx]) / s[c]
        limit = settings["min_scale"]
        if "state" in paths:
            with np.load(paths["state"]) as first, np.load(paths["state2"]) as second:
                same = (first["delta"][idx] * second["delta"][idx]) > 0.0
            if info.get("dynamics") == "rapid":
                from credo.proposals.repair import Evidence
                from credo.learners.consensus import judges

                ev = Evidence(x, Path(paths["art"]))
                ts, vl = judges(ev)
                original = (ev.gb[idx] - x[idx]) / s[c]
                agree = (original * delta > 0.20 * delta**2) | (ts[idx] < 0.45) | (vl[idx] > 0)
                # Fast variation needs two agreeing states plus an upstream agent.
                same &= agree
            low, high = settings["accept"][info["dynamics"]]
            limit = np.where(same, low, high)
            log["supported"] = int(same.sum())
        revert = abs(delta) < limit
        y[i[revert], c[revert]] = x[i[revert], c[revert]]
        log["reverted"] = int(revert.sum())
    if info["strategy"] == "intermittent":
        from credo.timing import transport

        with np.load(paths["mvae"]) as q:
            bank = dict(block=q["block"])
        with np.load(paths["joint"]) as q:
            bank["joint"] = q["mean"] * q["scale"] + q["center"]
        tracks = transport.segments(x, s, **settings["trace"])
        a, b = settings["weights"]
        out = transport.restore(x, s, y, bank, tracks, settings["rule"], weight=a + b * conf)
        log["transport"] = dict(candidates=len(tracks), confidence=conf, changed=int((y != out).sum()))
        y = out
    return y


def synchronize(x, base, paths, info, settings, log):
    from credo.timing import local_clock as lc, time_fusion as tf

    y = base.copy()
    s = spread(x)
    step = np.minimum(s, 1.6 * spread(np.diff(x, axis=0)))
    orientation = info["timing"].get("orientation", 0.0)
    both = zip(lc.read(Path(paths["clockA"])), lc.read(Path(paths["clockB"])))
    for (c, k, a), (_, _, b) in both:
        raw, paired, mean = tf.evidence(x[:, c], k, a, b, orientation)
        proposed, _ = tf.revise(raw, k, paired, mean, step[c], settings)
        loc = np.isfinite(x[:, c])
        y[loc, c] += settings["w"] * (x[loc, c] + proposed[loc] - base[loc, c])
    log["timing"] = dict(orientation=orientation, changed=int(np.sum((y != base) & np.isfinite(x))))
    return y


def main(work):
    p = json.loads((work / "config.json").read_text())["params"]
    options = p["options"]
    paths = p["proposals"]
    info = p["upstream"]["repairs"]
    strategy = info["strategy"]
    motion = info.get("dynamics")
    x = np.load(work / "dirty.npy")
    parent = Path(p["parent"])
    base = np.load(parent / "repaired.npy")
    flags = np.load(parent / "flags.npy")
    log = dict(strategy=strategy, dynamics=motion)
    y = base
    if strategy in ("intermittent", "coupled"):
        y = review(x, base, paths, info, options["review"], log)
    elif strategy == "clock" and motion in options["clock"]:
        y = synchronize(x, base, paths, info, options["clock"][motion], log)
    change = y != base
    flags[change] = y[change] != x[change]
    np.save(work / "repaired.npy", y)
    np.save(work / "flags.npy", flags)
    record = dict(version="v11", mode=p["mode"], changed_vs_parent=int(change.sum()), repairs=log)
    (work / "meta.json").write_text(json.dumps(record, default=lambda v: v.tolist()))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
