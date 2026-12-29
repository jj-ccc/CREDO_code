"""Final partial reversal of unsupported changes in rapidly moving or intermittent series."""

from pathlib import Path
import json, sys
import numpy as np


from credo.spectral import review


def apply(x, y, art, opts):
    length = int(opts["width"])
    b = review.evidence(x, y, art, (length,))
    if not len(b["t"]):
        return y, {}
    score = review.disagreement(b, str(length), opts["agents"])
    weight = review.weight(b, score, opts["cut"], opts["power"])
    change = weight < 1.0
    idx = b["t"][change], b["c"][change]
    result = y.copy()
    result[idx] = x[idx] + weight[change] * (y[idx] - x[idx])
    return result, dict(
        edited=int(change.sum()),
        removed=int((weight == 0.0).sum()),
        screened=len(weight),
    )


def main(work):
    p = json.loads((work / "config.json").read_text())["params"]
    parent = Path(p["parent"])
    base = np.load(parent / "repaired.npy")
    flags = np.load(parent / "flags.npy")
    y = base
    info = p["upstream"]
    log = dict(strategy="inherit", dynamics=info.get("dynamics"))
    if review.eligible(info):
        x = np.load(work / "dirty.npy")
        y, details = apply(x, base, p["proposals"]["art"], p["options"])
        log.update(strategy="spectral", **details)
        change = y != base
        flags[change] = x[change] != y[change]
    np.save(work / "repaired.npy", y)
    np.save(work / "flags.npy", flags)
    meta = dict(
        mode=p["mode"],
        version="v14",
        repairs=log,
        changed_vs_parent=int((y != base).sum()),
    )
    (work / "meta.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
