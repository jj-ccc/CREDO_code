"""Refine the upstream time-alignment vote only if the joint activation test fired."""

from pathlib import Path
import numpy as np
from . import lag, span
from credo.proposals.repair import spread
from catboost import CatBoostClassifier, CatBoostRegressor


def opts(dynamics):
    if dynamics == "rapid":
        return dict(opening=0.18, cut=0.23, sustain=0.48, mix=0.72, add=0.6)
    return dict(opening=0.13, cut=0.15, sustain=0.48)


def correct(x, previous, dynamics, folder=None):
    folder = Path(folder) if folder else Path(__file__).resolve().parent / "calibration"
    s = spread(x)
    ids, h = lag.candidates(x, s)
    if not len(ids):
        return previous, dict(events=0)
    gate = [CatBoostClassifier().load_model(str(folder / f"clock{k}.cbm")) for k in (0, 1)]
    q = lag.probability(ids, h, gate, "varied")
    scale = span.consensus(ids, q)
    points = [CatBoostRegressor().load_model(str(folder / f"point{k}.cbm")) for k in (0, 1)]
    post = span.point_scores(x, s, ids, q, points, threshold=0.12, stride=8, reach=600)
    rows = span.prepare(x, s, ids, q, post)
    if not rows:
        return previous, dict(events=0)
    y = span.fuse(x, previous, rows, scale, **opts(dynamics))
    return y, dict(
        candidates=len(rows),
        orientation=scale,
        changed=int(np.sum((y != previous) & np.isfinite(x))),
    )
