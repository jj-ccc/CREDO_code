"""Combine the two-round upstream agents and conditional posteriors on a single input."""

from pathlib import Path
import json, sys
import numpy as np


from credo.proposals.repair import Evidence
from credo.learners import control
from credo.alignment import review, predict


def pool(paths):
    with np.load(paths["mvae"]) as q:
        bank = dict(block=q["block"])
    with np.load(paths["joint"]) as q:
        bank["joint"] = q["mean"] * q["scale"] + q["center"]
    posterior = 0.0
    for k in ("temporal", "temporal2"):
        with np.load(paths[k]) as q:
            posterior = posterior + 0.5 * q["prob"].astype("f")
    return bank, posterior


def fill(x, y, base, paths, motion, strategy, opts):
    bridge = opts["bridges"][motion][0]
    setting = opts["impute"][motion]
    with np.load(paths[bridge]) as data:
        t, c, proposal = predict.predict(data, base, **setting["rule"])
    w = setting["single"] if strategy == "prior" else setting["multi"]
    y[t, c] = base[t, c] + w * (proposal - base[t, c])
    record = dict(bridge=bridge, measurements=len(t), weight=w)
    cycles = [k for k in opts["cyclic"] if k in paths]
    if cycles:
        # Multiple fold partitions and window lengths for intermittent high-load channels.
        estimate = 0.0
        for k in cycles:
            with np.load(paths[k]) as data:
                cols = data["channels"]
                estimate = estimate + data["mean"] / len(cycles)
        i, j = np.where(~np.isfinite(x[:, cols]))
        loc = i, cols[j]
        chrono = y[loc] - base[loc]
        new = estimate[i, j] - base[loc]
        cw, vw = opts["blend"]
        y[loc] = base[loc] + (cw / w) * chrono + vw * new
        record.update(cyclic=cols.tolist(), models=len(cycles), weights=[cw, vw])
    return record


def main(work):
    params = json.loads((work / "config.json").read_text())["params"]
    parent = Path(params["parent"])
    opts = params["options"]
    paths = params["proposals"]
    meta = params["upstream"]
    motion = meta["repairs"].get("dynamics")
    strategy = review.branch(meta)
    x = np.load(work / "dirty.npy")
    base = np.load(parent / "repaired.npy")
    f = np.load(parent / "flags.npy")
    y = base.copy()
    log = dict(dynamics=motion, strategy=strategy)
    if strategy == "clock":
        from credo.alignment import alignment

        y, log["timing"] = alignment.correct(x, base, motion)
    if strategy in ("coupled", "intermittent"):
        ev = Evidence(x, Path(params["art"]))
        bank, prob = pool(paths) if strategy == "intermittent" else (None, None)
        net = control.pool(*[dict(np.load(paths[k])) for k in ("state", "state2")])
        y, log["review"] = review.review(ev, base, meta, net, bank, prob, opts["reviews"][motion])
    if any(k in paths for k in opts["bridges"].get(motion, [])):
        log["gaps"] = fill(x, y, base, paths, motion, strategy, opts)
    change = y != base
    f[change] = y[change] != x[change]
    np.save(work / "repaired.npy", y)
    np.save(work / "flags.npy", f)
    info = dict(
        version="v10",
        mode=meta["mode"],
        changed_vs_parent=int(change.sum()),
        repairs=log,
    )
    (work / "meta.json").write_text(json.dumps(info, default=lambda v: v.tolist()))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
