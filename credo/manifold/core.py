import copy
import json
import os
import time

import numpy as np

from . import prep
from .common import CONT


def _t(meta, key, t0):
    meta.setdefault("timing", {})[key] = round(time.time() - t0, 2)
    return time.time()


def zero_grad_runs(X, obs, ctype, min_len=8):
    """C1: continuous channels, runs (>= min_len cells) of zero first difference among observed values"""
    T, C = X.shape
    M = np.zeros((T, C), bool)
    for c in range(C):
        if ctype[c] != CONT:
            continue
        x = X[:, c]
        z = np.r_[False, (np.diff(x) == 0) & obs[1:, c] & obs[:-1, c]]
        d = np.diff(np.r_[0, z.astype(np.int8), 0])
        st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        for s, e in zip(st, en):
            if e - s + 1 >= min_len:
                M[s - 1 : e, c] = True
    return M


def save_art(art, name, obj):
    if not art:
        return
    os.makedirs(art, exist_ok=True)
    p = os.path.join(art, name)
    if isinstance(obj, np.ndarray):
        np.save(p, obj)
    else:
        json.dump(obj, open(p, "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def part_a(ctx, rid, tau_abs, meta, art, tag):
    from .part_a import lfdr, anchors

    ctx.pi = lfdr.initial_pi(ctx)
    ctx.abs_clean = lfdr.absolute_clean(ctx.pi, ctx.obs, tau_abs=tau_abs)
    ctx.susp = lfdr.suspicious(ctx.pi, ctx.obs)
    an = anchors.make_anchors(ctx, rid)
    for k, v in an.items():
        setattr(ctx, k, v)
    if art:
        np.save(os.path.join(art, f"pi_{tag}.npy"), ctx.pi.astype(np.float32))
        np.savez_compressed(
            os.path.join(art, f"anchors_{tag}.npz"),
            train=ctx.train_anchor,
            val=ctx.val_anchor,
            vol_bin=ctx.vol_bin,
            w_val=ctx.w_val.astype(np.float32),
            fold=ctx.fold,
        )
