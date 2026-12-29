"""Velocity references and independent clocks for temporal correspondence."""

import sys
from pathlib import Path
import numpy as np


from credo.learners.spectrum import linear
from credo.alignment import lag
from credo.proposals.repair import spread


def encode(x):
    s = spread(x)
    med = np.nanmedian(x, axis=0)
    filled = linear(x)
    step = spread(np.diff(filled, axis=0)) / s
    u = ((filled - med) / s).clip(-60.0, 60.0)
    raw = np.diff(u, axis=0) / np.maximum(0.0003, step)
    v = np.arcsinh(raw).clip(-4.0, 4.0)
    p = np.arange(3, 49)
    ac = np.stack([np.mean(v[:-k] * v[k:], axis=0) for k in p]) / np.maximum(
        1.0e-5, np.mean(v * v, axis=0)
    )
    period = p[np.argmax(ac, axis=0)]
    reliability = np.max(ac, axis=0)
    ref = lag.references(x, s)
    meta = np.column_stack(
        [
            np.maximum(0.0003, step),
            period,
            reliability,
            np.mean(abs(v) < 0.035, axis=0),
            np.std(v, axis=0),
            *[a[2] for a in ref],
        ]
    )
    z = np.stack([u, np.isfinite(x), *[a[1].clip(-6.0, 6.0) for a in ref]], axis=-1)
    return np.ascontiguousarray(z.transpose(1, 0, 2).astype("f")), meta.astype("f")
