"""Estimate expert evidence and fit the two manifold rounds on a single dirty input."""

from pathlib import Path
import json
import shutil
import numpy as np
from .repair import config
from .routing import decide_v6
from .manifold import pipeline
from .manifold.judges import cpu, gpu
from .candidates import candidates


def project(x, ts, opts, folder, state, judges=None, cache=None):
    """Project with an existing manifold and return the segment description.

    Candidate discovery and the final projection share weights. Later passes
    can add judge scores and cached estimates without training the VAE again.
    """
    folder.mkdir(parents=True, exist_ok=True)
    if not list(folder.glob("repaired_centred_*.npy")):
        for pattern in ("state_r2s*.npz", "model_r2_seed*", "a6_judged.pkl"):
            for src in state.glob(pattern):
                link = folder / src.name
                if not link.exists():
                    link.symlink_to(src.resolve())
        if judges:
            for name in ["judges.npz", "v6_judges.npz"]:
                link = folder / name
                if not link.exists():
                    link.symlink_to(judges.resolve())
        if cache:
            for stem in ("ml", "mp", "det", "std", "chronos"):
                path = cache / (stem + ".npz")
                link = folder / ("mc_" + path.name)
                if path.exists() and not link.exists():
                    link.symlink_to(path.resolve())
        pipeline.run(x, ts, opts, folder, fitted=True)
    return next(folder.glob("segments_centred_*.json"))


def fit(dirty, folder, source, key, ts=None):
    """Fit the input-specific evidence and select a projection rule.

    dirty contains only observed values. The key names the input for seeded
    routines. The returned directory contains the typed segment projections
    consumed by repair.run. route.json records the decision statistics.
    """
    root = folder.resolve()
    cfg = config(source)
    x = np.asarray(np.load(dirty), dtype=float)
    if ts is None:
        ts = np.arange(1, len(x) + 1, dtype=np.int64)
    state = root / "manifold"
    if not (state / "complete").exists():
        print("Training the manifold and querying both agents", flush=True)
        pipeline.run(x, ts, cfg["initial"], state)
        (state / "complete").touch()
    inputs = root / "signals" / key
    inputs.mkdir(parents=True, exist_ok=True)
    for name, t in [("dirty", x), ("ts", ts)]:
        np.save(inputs / (name + ".npy"), t)
    job = dict(
        rel=key,
        split="test",
        art=str(root),
        state=str(state),
        dirty=x,
        ts=ts,
        rpca=cfg["initial"]["rpca"],
        stair=cfg["candidate_scan"]["configs"][0][2],
    )
    j = root / "judges" / key / "judges.npz"
    j.parent.mkdir(parents=True, exist_ok=True)
    if not j.exists():
        cpu.run_cell(job)
    # Scan once before computing the temporal judge on the candidate set.
    scan = dict(cfg["candidate_scan"], rpca=job["rpca"])
    project(x, ts, scan, root / "scan", state)
    gpu.BENCH = str(root)
    gpu.DATA_ROOT = str(root / "signals")
    gpu.ARTS = {"test": str(root)}
    gpu.WORK = str(root / "evidence")
    Path(gpu.WORK).mkdir(parents=True, exist_ok=True)
    with np.load(j) as v:
        forward = "lfdr_J3" not in v.files
    if forward:
        gpu.process_part(key, "test", 0, 1, "cuda:0")
    cpu.run_cell(job, row_only=True)
    with np.load(j) as v:
        route = decide_v6(x, v)
    (root / "route.json").write_text(json.dumps(route, indent=2))
    mode = route["mode"]
    print("Selected rule", mode, flush=True)
    opts = cfg[mode].copy()
    if mode == "fwide" and route["disabled_stuck"]:
        opts.update(type_gate=True, type_odds_per_channel=route["disabled_stuck"])
    # Only cell-level modes need proposals for individual gaps.
    cache = root / "candidates"
    if mode != "rowonly" and not (cache / "holes.json").exists():
        preliminary = {k: v for k, v in opts.items() if k not in ("nat_veto", "scale_detect", "s6")}
        segments = project(x, ts, preliminary, root / "support", state, j)
        with np.load(state / "state_r2s.npz") as st, np.load(j) as ju:
            candidates(x, key, st, ju, segments, cache)
    art = root / "projection" / key
    project(x, ts, opts, art, state, j, cache)
    return art, mode
