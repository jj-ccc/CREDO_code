"""Regenerate Track A and B inputs from locally obtained, clean matrices."""

import argparse
import json
import random
from pathlib import Path
import numpy as np
from .faults import Injector, compute_scales

SOURCES = json.loads((Path(__file__).resolve().parents[2] / "configs/sources.json").read_text())


def load_clean(path):
    """Read truth columns in source order, excluding timestamps."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path).astype(float)
    if path.suffix == ".data":
        table = np.loadtxt(path, delimiter=",")
        return table[:, 1 + (table.shape[1] - 1) // 2 :].copy()
    import pandas as pd

    return pd.read_csv(path).drop(columns=["date"], errors="ignore").to_numpy(dtype=float)


def row_noise(x, rate, seed):
    """Whole-row Gaussian perturbations. Two seeded streams match SHoTClean."""
    n, c = x.shape
    count = int(rate * n)
    if not 0 <= count <= n - 100:
        raise ValueError("Too few eligible rows for this rate")
    rng = random.Random(seed)
    used = set()
    while len(used) < count:
        used.add(rng.randrange(100, n))
    indices = np.array(sorted(used), dtype=np.int64)
    y = x.copy()
    std = abs(x.mean(axis=0) * 0.3)
    draws = np.random.RandomState(seed).normal(0.0, std, size=(count, c))
    y[indices] = np.clip(x[indices] + draws, x.min(0), x.max(0))
    fam = np.full(x.shape, -1, np.int8)
    fam[indices] = 9
    return dict(dirty=y, fam=fam)


def faults(x, source, scenario, seed, anomaly=None, scales=None):
    """Inject cell faults and retain family, event and difficulty labels.

    The source, scenario and replicate seed determine placement. For SWaT,
    the exclusion mask keeps synthetic faults away from recorded events.
    Labels stay with the evaluator and are never passed to the cleaner.
    """
    meta = SOURCES[source]
    if anomaly is None:
        if source == "SWaT":
            raise ValueError("Supply the local SWaT exclusion mask with --anomaly")
        anomaly = np.zeros(len(x), bool)
    if scales is None:
        scales = compute_scales(x, meta["period"], meta["constant_channels"])
    z = Injector(x, meta, scales, anomaly, scenario, seed).run()
    return dict(dirty=z.dirty, fam=z.fam, event=z.eid, tier=z.tier)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clean", type=Path)
    parser.add_argument("--source", choices=SOURCES, required=True)
    parser.add_argument("--scenario", default="mixed_r20", help="Use r0.200 for row noise")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--anomaly", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    x = load_clean(args.clean)
    if args.scenario.startswith("r0."):
        z = row_noise(x, float(args.scenario[1:]), args.seed)
    else:
        z = faults(
            x, args.source, args.scenario, args.seed, np.load(args.anomaly) if args.anomaly else None
        )
    args.out.mkdir(parents=True, exist_ok=True)
    for k, t in z.items():
        np.save(args.out / (k + ".npy"), t)
    print(f"{x.shape[0]} rows, {x.shape[1]} channels. Injected fraction {np.mean(z['fam']>=0):.5f}")


if __name__ == "__main__":
    main()
