"""Fit the hierarchical manifold or apply the selected rule to its checkpoint."""

from hashlib import sha256
import numpy as np


def run_id_of(dirty):
    return sha256(np.ascontiguousarray(dirty).tobytes()).hexdigest()[:16]


def run(dirty, ts, params, folder, *, fitted=False):
    from .core_s3 import run_s3v2
    from .core_v2 import run_partc_saved

    rid = sha256(np.ascontiguousarray(dirty).tobytes()).hexdigest()[:16]
    folder.mkdir(exist_ok=True, parents=True)
    meta = dict(run_id=rid, params=params)
    return (run_partc_saved if fitted else run_s3v2)(dirty, ts, params, rid, meta, str(folder))
