"""Continue one frozen v7 run in the benchmark sandbox with its read-only VAE state."""

import json
from pathlib import Path
import sys
import numpy as np


from credo.proposals.repair import Evidence, refine


def main(work):
    params = json.loads((work / "config.json").read_text())["params"]
    art = Path(params["art"])
    (path,) = art.glob("repaired_centred_*.npy")
    flags = path.with_name(path.name.replace("repaired_", "flags_"))
    x = np.load(work / "dirty.npy")
    base = np.load(path)
    y, f, info = refine(Evidence(x, art), base, np.load(flags), params["mode"], params["options"])
    np.save(work / "repaired.npy", y)
    np.save(work / "flags.npy", f)
    meta = dict(
        version="v8",
        mode=params["mode"],
        changed_vs_parent=int(np.count_nonzero(y != base)),
        repairs=info,
    )
    (work / "meta.json").write_text(json.dumps(meta, default=lambda v: v.tolist()))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
