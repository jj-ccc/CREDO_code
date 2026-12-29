"""One continuation of the v14 predictions. Only observations and fitted proposals enter."""

from pathlib import Path
import json, sys
import numpy as np


from credo.refinement import states, affine, gaps, cardiac, evidence


def refine(x, parent, p, disabled="", mask=7):
    mode = p["mode"]
    y = parent.copy()
    log = {}
    if mode == "beat":
        m = json.loads(Path(p["beat"]).read_text())
        y, level = cardiac.protect(x, parent, m["rr"], p["fs"], remove=disabled)
        log.update(task="beat", noise_contrast=level)
    elif mode == "rowonly":
        info = states.edges(x, parent)
        if info and disabled != "step":
            y = states.transitions(x, parent, proposals=info)
        log.update(task="row", edges=len(info))
    else:
        dyn = p["dynamics"]
        log.update(task=p["strategy"], dynamics=dyn)
        if p["strategy"] in ("coupled", "intermittent"):
            z = np.load(Path(p["pre_review"]) / "repaired.npy")
            q = evidence.features(x, z, p["art"])
            if q:
                idx = q["t"], q["c"]
                alpha = evidence.weight(q, mask=mask)
                y[idx] = x[idx] + alpha * (z[idx] - x[idx])
                log["n_review"] = len(alpha)
            if dyn == "rapid" and disabled != "affine":
                h = affine.adjust(y, affine.statistics(y, 55), 3.5, 1.35, 1.0)
                log["n_gain"] = int((h != y).sum())
                y = h
        elif dyn == "plant" and p["strategy"] == "prior" and disabled != "excursion":
            y = states.plant(x, y)
            log["n_shape"] = int((y != parent).sum())
        if p.get("cyclic") and disabled != "gap":
            joint = np.load(Path(p["joint"]) / "repaired.npy")
            y = gaps.bridge(x, y, joint, p["cyclic"], 0.15, 1.0, 2.0)
            log["n_gap"] = int(np.sum((y != parent) & ~np.isfinite(x)))
    return y, log


def main(work):
    p = json.loads((work / "config.json").read_text())["params"]
    src = Path(p["parent"])
    y0 = np.load(src / "repaired.npy")
    flags = np.load(src / "flags.npy")
    x = np.load(work / "dirty.npy")
    y, summary = refine(x, y0, p)
    change = y != y0
    flags[change] = x[change] != y[change]
    np.save(work / "repaired.npy", y)
    np.save(work / "flags.npy", flags)
    info = dict(version="v17", mode=p["mode"], repairs=summary, changed_vs_parent=int(change.sum()))
    (work / "meta.json").write_text(json.dumps(info))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
