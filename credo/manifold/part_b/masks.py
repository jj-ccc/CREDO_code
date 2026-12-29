"""CREDO B2: training masks and denoising augmentation (spec 'B2 遮盖与去噪增强').

Per training window one mask family is drawn:
  50%  channel-subset block : 25% of the channels (at least 1) hide the SAME length-128 block. The subset is drawn like a
                              C2 colour class: random order, a channel is skipped while one of its 3 partners (either
                              direction) is already in the subset; if that leaves fewer than 25% the rest is filled randomly.
  30%  channel segments     : 1..3 channels (at most C), each one segment, length log-uniform in [16, 256], own start.
  20%  points + time block  : 5% of the cells at random + one all-channel time block, length uniform in 8..64.
The hidden fraction is capped at 25% (excess hidden cells are released at random; it only triggers for C <= 2).

Denoising (30% of windows): noise of amplitude f * sigma_c, f log-uniform in [0.1, 1], sigma_c = std of the channel's
visible values in the window; half white, half first-order low-pass (AR(1) coefficient a ~ U(0.5, 0.95), unit stationary
variance). Added to visible encoder-input cells only; the training target is untouched.
"""

import numpy as np
from scipy.signal import lfilter

P_SUBSET, P_SEGMENT = 0.5, 0.3  # remaining 0.2 = points + time block
MAX_HIDDEN = 0.25
BLOCK = 128
SEG_MIN, SEG_MAX = 16, 256
POINT_FRAC = 0.05
TBLOCK_MIN, TBLOCK_MAX = 8, 64
NOISE_P, NOISE_LO, NOISE_HI = 0.3, 0.1, 1.0


def _adjacency(partners, C):
    adj = [set() for _ in range(C)]
    if partners is None:
        return adj
    P = np.asarray(partners)
    for c in range(min(C, len(P))):
        for p in np.atleast_1d(P[c]):
            p = int(p)
            if 0 <= p < C and p != c:
                adj[c].add(p)
                adj[p].add(c)
    return adj


def _subset_channels(rng, C, k, adj):
    order = rng.permutation(C)
    chosen, banned = [], np.zeros(C, bool)
    for c in order:
        if len(chosen) == k:
            break
        if banned[c]:
            continue
        chosen.append(int(c))
        banned[c] = True
        for p in adj[c]:
            banned[p] = True
    if len(chosen) < k:
        rest = [int(c) for c in order if c not in set(chosen)]
        chosen += rest[: k - len(chosen)]
    return np.array(chosen, int)


def sample_train_mask(rng, W, C, partners=None, block=BLOCK, adj=None):
    """-> hidden (W, C) bool. `adj` (list of partner sets) may be passed to avoid rebuilding it per window."""
    if adj is None:
        adj = _adjacency(partners, C)
    hid = np.zeros((W, C), bool)
    u = rng.random()
    if u < P_SUBSET:
        k = max(1, int(round(0.25 * C)))
        ch = _subset_channels(rng, C, k, adj)
        L = min(block, W)
        s = int(rng.integers(0, W - L + 1))
        hid[s : s + L, ch] = True
    elif u < P_SUBSET + P_SEGMENT:
        n = int(min(C, rng.integers(1, 4)))
        for c in rng.choice(C, n, replace=False):
            L = int(round(np.exp(rng.uniform(np.log(SEG_MIN), np.log(SEG_MAX)))))
            L = min(max(L, 1), W)
            s = int(rng.integers(0, W - L + 1))
            hid[s : s + L, c] = True
    else:
        hid |= rng.random((W, C)) < POINT_FRAC
        L = min(int(rng.integers(TBLOCK_MIN, TBLOCK_MAX + 1)), W)
        s = int(rng.integers(0, W - L + 1))
        hid[s : s + L, :] = True
    cap = int(np.floor(MAX_HIDDEN * W * C))
    n_h = int(hid.sum())
    if n_h > cap:
        idx = np.flatnonzero(hid)
        hid.flat[rng.choice(idx, n_h - cap, replace=False)] = False
    return hid


def add_input_noise(rng, x, vis, p=NOISE_P, lo=NOISE_LO, hi=NOISE_HI):
    """x (W, C) scaled window, vis (W, C) bool -> noisy copy of x (visible cells only). 30% of windows get noise."""
    if rng.random() >= p:
        return x
    W, C = x.shape
    f = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    sig = np.zeros(C)
    for c in range(C):
        v = x[vis[:, c], c]
        if v.size >= 2:
            sig[c] = float(np.std(v))
    e = rng.standard_normal((W, C))
    if rng.random() < 0.5:
        a = float(rng.uniform(0.5, 0.95))
        e = lfilter([np.sqrt(1.0 - a * a)], [1.0, -a], e, axis=0)
    return x + np.where(vis, f * sig[None, :] * e, 0.0).astype(x.dtype)
