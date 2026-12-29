"""CREDO waveform projection and residual filtering."""

import numpy as np
from .manifold.part_c2.noise_ecg import beat_manifold
from .learners import beat
from .refinement import cardiac


def restore(x, fs=360):
    x = np.asarray(x, dtype=float)
    y, m = beat_manifold(x, dict(baseline=True, sub=0.2), seed=0)
    y = beat.predict(x, y, m["rr"], m["sigma_c"], span=12, width=0.55)
    y, _ = cardiac.protect(x, y, m["rr"], fs)
    return y
