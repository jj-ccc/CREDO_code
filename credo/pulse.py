"""CREDO waveform projection and residual filtering."""

import numpy as np
from .manifold.part_c2.noise_ecg import _fill_nan, beat_manifold
from .learners import beat
from .refinement import cardiac


def restore(x, fs=360, *, return_info=False):
    """Restore a pulse train, keeping the original input if beat fitting declines it."""
    observed = x
    x = np.asarray(x, dtype=float)
    # beat_manifold restores its input's missing positions before returning.
    # Give all three stages the same finite signal.
    if not np.isfinite(x).all():
        x = _fill_nan(x)
    y, m = beat_manifold(x, dict(baseline=True, sub=0.2), seed=0)
    if "skip" in m:
        y = np.asarray(observed)
    else:
        y = beat.predict(x, y, m["rr"], m["sigma_c"], span=12, width=0.55)
        y, _ = cardiac.protect(x, y, m["rr"], fs)
    return (y, m) if return_info else y
