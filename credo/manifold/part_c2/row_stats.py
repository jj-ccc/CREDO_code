import json
import os
import sys

import numpy as np

OOB_Z = 1.6448536269514722
ROW_MAX = 3


def _runs_bool(m):
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def d_row_star_cells(z, obs, thr=4.0, frac=0.5, row_max=None, min_obs=1):
    """z (T, C) judge z (NaN = not evaluated); obs (T, C) observed mask. Flag = obs & finite & |z| > thr.
    row_max: if set, simultaneous rows only count in runs of <= row_max such rows (as v5's row_segs); None = no run rule.
    """
    z = np.asarray(z, float)
    obs = np.asarray(obs, bool) & np.isfinite(z)
    fl = obs & (np.abs(np.nan_to_num(z, nan=0.0)) > thr)
    nob = obs.sum(1)
    nf = fl.sum(1)
    ok = nob >= min_obs
    anyr = ok & (nf >= 1)
    sim = ok & (nf >= 1) & (nf >= frac * np.maximum(nob, 1))
    if row_max is not None:
        keep = np.zeros_like(sim)
        for s, e in zip(*_runs_bool(sim)):
            if e - s <= row_max:
                keep[s:e] = True
        sim = keep
    na = int(anyr.sum())
    return dict(
        d_row_star=float(sim.sum() / na) if na else 0.0,
        n_any=na,
        n_sim=int(sim.sum()),
        flag_rate=float(fl.sum() / max(obs.sum(), 1)),
        any_share=float(na / max(len(z), 1)),
    )


def d_row_star(row_lfdr, z, obs, lfdr_thr=0.5, oob=OOB_Z, frac=0.5):
    """row_lfdr (T,) row judge lfdr; z (T, C) judge z for the out-of-band test (NaN = not evaluated); obs (T, C) observed."""
    obs = np.asarray(obs, bool)
    o = obs & np.isfinite(z)
    ob = o & (np.abs(np.nan_to_num(np.asarray(z, float), nan=0.0)) > oob)
    nob = np.maximum(obs.sum(1), 1)
    rj = np.nan_to_num(np.asarray(row_lfdr, float), nan=1.0) < lfdr_thr
    anyr = rj & (ob.sum(1) >= 1)
    sim = anyr & (ob.sum(1) >= frac * nob)
    na = int(anyr.sum())
    return dict(
        d_row_star=float(sim.sum() / na) if na else 0.0,
        n_any=na,
        n_sim=int(sim.sum()),
        any_share=float(na / max(len(obs), 1)),
    )


def d_row_classic(z, obs):
    """v5 d_row (= judges/cpu.oob_stats row_simultaneity on |z_J1loc|)"""
    oz = np.abs(np.asarray(z, float))
    ev = np.isfinite(oz)
    oob = ev & (oz > OOB_Z)
    n_oob = int(oob.sum())
    nob = np.asarray(obs, bool).sum(1)
    rw = (nob > 0) & (oob.sum(1) >= 0.5 * np.maximum(nob, 1))
    keep = np.zeros(len(oz), bool)
    for s, e in zip(*_runs_bool(rw)):
        if e - s <= ROW_MAX:
            keep[s:e] = True
    return float(oob[keep].sum() / n_oob) if n_oob else 0.0


VARIANTS = [(src, thr) for src in ("J1loc", "J2") for thr in (1.645, 2.576, 3.29, 4.0, 6.0)]


def cell_row_stats(judges, dirty):
    """judges: path to judges.npz (or its dir) or an npz-like mapping; dirty: (T, C) array or path. Returns the classic d_row,
    the default d_row_star (row judge + J2 OOB majority; d_row_star_J1 with J1loc OOB) and the cell-flag variants
    d_row*_<src>_<thr> (+ _r3 = with the <= 3-row run rule)."""
    if isinstance(judges, str):
        judges = np.load(
            judges if judges.endswith(".npz") else os.path.join(judges, "judges.npz"), allow_pickle=True
        )
    X = np.load(dirty) if isinstance(dirty, str) else np.asarray(dirty)
    obs = ~np.isnan(X)
    out = dict(T=int(X.shape[0]), C=int(X.shape[1]))
    z1 = np.asarray(judges["z_J1loc"], float)
    out["d_row"] = d_row_classic(z1, obs)
    for src, thr in VARIANTS:
        k = "z_" + src
        if k not in getattr(judges, "files", judges):
            continue
        z = np.asarray(judges[k], float)
        r = d_row_star_cells(z, obs, thr)
        r3 = d_row_star_cells(z, obs, thr, row_max=ROW_MAX)
        tag = f"{src}_{thr:g}"
        out["d_row*_" + tag] = r["d_row_star"]
        out["d_row*_" + tag + "_r3"] = r3["d_row_star"]
        out["flag_rate_" + tag] = r["flag_rate"]
        out["any_share_" + tag] = r["any_share"]
    files = getattr(judges, "files", judges)
    zm = np.asarray(judges["z_J2"], float) if "z_J2" in files else z1
    r = d_row_star(judges["row_lfdr"], zm, obs)
    out.update(
        d_row_star=r["d_row_star"],
        n_any=r["n_any"],
        n_sim=r["n_sim"],
        any_share=r["any_share"],
        d_row_star_J1=d_row_star(judges["row_lfdr"], z1, obs)["d_row_star"],
    )
    return out
