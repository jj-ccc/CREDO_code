"""Fitted repair proposals, clock alignment, continuity and final evidence gating."""

import importlib
import json
from pathlib import Path
import subprocess
import sys
import os
import numpy as np

from .learners.schedule import needed
from .alignment.schedule import plan
from .continuity.worker import pathway

ROOT = Path(__file__).resolve().parent


def config(name):
    return json.loads((ROOT.parent / "configs" / (name + ".json")).read_text())


def materialize(work, dirty, params):
    work.mkdir(parents=True, exist_ok=True)
    link = work / "dirty.npy"
    if not link.exists():
        link.symlink_to(dirty.resolve())
    (work / "config.json").write_text(json.dumps(params, indent=2, default=str))


def fit(dirty, root, family, tag, art, pred, bank):
    """Fit one independent proposal on this input. Each trained expert resumes its own folds."""
    folder = root / "experts" / family / tag
    result = folder / "pred.npz"
    if result.is_file():
        return str(result)
    opts = config("training")[family][tag]
    args = dict(**opts, folder=str(folder))
    if family == "learners":
        module = dict(
            mvae="masked",
            temporal="temporal",
            temporal2="temporal",
            local="local_vae",
            traj="trajectory",
            traj2="trajectory",
            context="temporal",
            context2="temporal",
            noise2="noise_vae",
        )[tag]
        args["art"] = str(art)
    elif family == "alignment":
        args["base"] = str(pred / "repaired.npy")
        if tag in ("joint", "innovation"):
            module = "conditional"
        elif tag in ("state", "state2"):
            module = "state_vae"
            args.update(art=str(art), joint=bank["joint"], innovation=bank["innovation"])
        elif "cycle" in tag.lower():
            module = "cycle_vae"
        else:
            module = "bridge"
    else:
        args["parent"] = str(pred / "repaired.npy")
        module = "row_vae"
    materialize(folder, dirty, args)
    subprocess.run([sys.executable, "-m", f"credo.{family}.{module}", str(folder)], check=True)
    if not result.is_file():
        raise RuntimeError(f"Missing {result}")
    return str(result)


def run(dirty, art, root, mode, proposal_files=None):
    """Turn the typed projections in art into a repaired matrix and edit flags.

    Each stage reads its parent's output and records its decisions in meta.json.
    proposal_files can supply predictions previously fitted to the same input.
    Otherwise the scheduler fits just the experts requested for this route.
    """
    dirty = Path(dirty).resolve()
    root = Path(root).resolve()
    art = Path(art).resolve()
    x = np.load(dirty)
    opts = config("refinement")

    def stage(key, **fields):
        work = root / key
        if not (work / "meta.json").exists():
            p = dict(mode=mode, options=opts.get(key, {}), **fields)
            materialize(work, dirty, dict(params=p))
            importlib.import_module(f"credo.{key}.worker").main(work)
        return work, json.loads((work / "meta.json").read_text())

    def expert(family, tag, pred):
        if proposal_files is not None:
            return proposal_files[family][tag]
        return fit(dirty, root, family, tag, art, pred, bank)

    pre, _ = stage("proposals", art=art)
    bank = {}
    if mode != "rowonly":
        for tag in needed(x, mode, opts["learners"]):
            bank[tag] = expert("learners", tag, pre)
    initial, info = stage("learners", art=art, parent=pre, proposals=bank)
    # The learner output determines which alignment experts to evaluate.
    follow = {}
    for tag in plan(x, info, opts["alignment"]):
        if tag not in bank:
            bank[tag] = expert("alignment", tag, initial)
        follow[tag] = bank[tag]
    from .alignment.review import branch

    if branch(info) == "intermittent":
        follow.update({key: bank[key] for key in ("mvae", "temporal", "temporal2")})
    aligned, meta = stage("alignment", art=art, parent=initial, upstream=info, proposals=follow)
    state = meta["repairs"]
    strategy = state["strategy"]
    motion = state.get("dynamics")
    timing = opts["timing"]
    paths = {}
    gate = strategy in ("coupled", "intermittent")
    if gate:
        paths["prior"] = str(initial / "repaired.npy")
        if motion in timing["review"]["accept"]:
            paths.update({k: bank[k] for k in ("state", "state2")})
            if motion == "rapid":
                paths["art"] = str(art)
        if strategy == "intermittent":
            paths.update(joint=bank["joint"], mvae=bank["mvae"])
    # Local clock shifts need correspondence estimates before value refinement.
    if strategy == "clock" and motion in timing["clock"]:
        from .timing.correspondence import estimate

        for key in timing["models"]:
            out = root / "experts" / "clock" / key
            if proposal_files is not None:
                out = Path(proposal_files["clock"][key])
            if not (out / "done.json").exists():
                if proposal_files is not None:
                    raise FileNotFoundError(out)
                out.mkdir(parents=True, exist_ok=True)
                files = [ROOT / "timing" / "calibration" / f"{key}_fold{i}.pt" for i in (0, 1)]
                estimate(x, files, out, kmax=16)
            paths[key] = str(out)
    track, _ = stage("timing", parent=aligned, upstream=meta, proposals=paths)
    row = {}
    if mode == "rowonly":
        dispatch = pathway(x, np.load(track / "repaired.npy"))[0]
        for tag in opts["continuity"]["aggregate"].get(dispatch, {}).get("names", []):
            row[tag] = expert("continuity", tag, track)
    joint, _ = stage("continuity", parent=track, proposals=row, upstream=dict(mode=mode))
    # Keep the pre-review output available to the final gate.
    strategy_info = dict(strategy=strategy, dynamics=motion)
    spectral, _ = stage(
        "spectral",
        parent=joint,
        upstream=dict(mode=mode, **strategy_info),
        proposals=dict(art=art) if gate else {},
    )
    if gate:
        strategy_info.update(art=art, pre_review=joint)
    if state.get("gaps", {}).get("models", 0):
        strategy_info.update(cyclic=state["gaps"]["cyclic"], joint=initial)
    final, _ = stage("refinement", parent=spectral, **strategy_info)
    return np.load(final / "repaired.npy"), np.load(final / "flags.npy")
