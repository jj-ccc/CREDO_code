"""Native benchmark continuation from the frozen CREDO estimates."""

from pathlib import Path
import json, sys
import numpy as np


from credo.proposals.repair import Evidence
from credo.learners import (
    beat,
    route,
    control,
    phase_energy,
    agent,
    policy,
    specialist,
    impute,
    variance,
    patch,
)


def predictions(path, keys):
    with np.load(path) as f:
        return {k: f[k] for k in keys}


def main(work):
    params = json.loads((work / "config.json").read_text())["params"]
    root = Path(__file__).resolve().parent
    art = Path(params["art"])
    parent = Path(params["parent"])
    opts = params["options"]
    mode = params["mode"]
    paths = params["proposals"]
    x = np.load(work / "dirty.npy")
    base = np.load(parent / "repaired.npy")
    f = np.load(parent / "flags.npy").copy()
    y = base.copy()
    if mode == "beat":
        m = json.loads(next(art.glob("c_ecg_*.json")).read_text())
        y = beat.predict(x, y, m["rr"], m["sigma_c"], **opts["ecg"])
        f |= y != base
        log = dict(rr=m["rr"])
    else:
        ev = Evidence(x, art)
        if mode == "rowonly":
            log = route.early(ev, y, f, mode, None)
        else:
            state = policy.background(ev)
            log = dict(dynamics=state)
            masked = predictions(paths["mvae"], ("point", "block", "long", "flat"))
            traj = None
            if "traj" in paths:
                a, b = [predictions(paths[t], ("missing", "flat")) for t in ("traj", "traj2")]
                traj = {k: 0.5 * (a[k] + b[k]) for k in a}
                del a, b
            bank = impute.prepare(ev) if state == "rapid" and np.isnan(x).any() else None
            early, masked = policy.initial(ev, y, f, mode, masked, traj, bank)
            log["early"] = early
            net = control.pool(
                *[predictions(paths[tag], ("prob", "delta")) for tag in ("temporal", "temporal2")]
            )
            info = policy.decide(ev, y, f, mode, masked, net)
            log["posterior"] = info
            short = predictions(paths["local"], ("prob", "delta"))
            local = specialist.isolated(ev, short)
            log["local"] = agent.post(ev, y, f, mode, masked, info, early, local, short)
            log["gap"] = agent.finish_gaps(ev, y, bank)
            if "noise2" in paths and opts.get("noise"):
                noise = predictions(paths["noise2"], ("prob", "delta"))
                log["noise"] = variance.project(ev, y, f, noise, **opts["projection"])
            if "context" in paths:
                a, b = [predictions(paths[t], ("prob", "delta")) for t in ("context", "context2")]
                log["context"] = patch.apply(ev, y, f, mode, masked, a, b)
            if opts["timing"] and state != "plant":
                log["timing"] = phase_energy.correct(ev, y, f, root / "calibration")
    np.save(work / "repaired.npy", y)
    np.save(work / "flags.npy", f)
    meta = dict(
        version="v9",
        mode=mode,
        changed_vs_parent=int(np.count_nonzero(y != base)),
        repairs=log,
    )
    (work / "meta.json").write_text(json.dumps(meta, default=lambda v: v.tolist()))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
