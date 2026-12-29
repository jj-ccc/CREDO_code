"""Combine the masked estimates with self-check denoiser probabilities."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from .consensus import judges


def features(ev, net):
    if not hasattr(ev, "posterior"):
        p = net["prob"].astype(np.float32)
        proba = p[:, :, 1:].max(-1)
        kind = p[:, :, 1:].argmax(-1) + 1
        d = net["delta"].astype(float)
        valid = np.isfinite(ev.x)
        pzero = p[:, :, 0]
        conf = 1 - pzero
        ev.posterior = proba, kind, d, valid, conf
    return ev.posterior


def weight(
    ev,
    y,
    f,
    net,
    mode="apply",
    kinds=None,
    limit=0.75,
    minimum=0.2,
    fraction=0.85,
    revoke=0.25,
    minview=0.0,
    fast=False,
):
    prob, kind, delta, valid, conf = features(ev, net)
    x = ev.x
    original = np.where(valid, (y - x) / ev.s, 0.0)
    active = valid & (original != 0)
    if mode == "verify":
        ts, vlm = judges(ev)
        agree = original * delta
        trust = 0.5 * np.clip(agree / np.maximum(original**2, 0.02), 0.0, 1.0) + 0.5 * conf
        trust += 0.25 * (vlm > 0) + 0.20 * (ts < 0.10)
        trust = uniform_filter1d(trust, 9, axis=0)
        alpha = np.clip(1.0 - fraction * (1 - trust), revoke, 1.0)
        step = alpha * original
        mask = active & (trust < limit) & (abs(original) > 0.2)
        keep = mask & (abs(step) < minimum)
        y[mask] = x[mask] + (step * ev.s)[mask]
        y[keep] = x[keep]
        f[keep] = False
        return int(mask.sum())
    choice = valid & (prob >= limit) & (abs(delta) >= minimum)
    if kinds is not None:
        choice &= np.isin(kind, kinds)
    if mode == "missing":
        choice &= ~active
    if mode == "blend":
        choice &= active
    if minview:
        proxy = np.where((kind == 1) | (kind == 4), ev.gl, ev.gb)
        choice &= (proxy - x) * delta > minview * delta**2 * ev.s
    step = (1 - fraction) * original + fraction * delta
    choice &= abs(step) >= minimum
    y[choice] = x[choice] + (step * ev.s)[choice]
    f[choice] = True
    return int(choice.sum())
