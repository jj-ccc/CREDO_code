import copy
import json
import os
import time

import numpy as np

from . import prep
from .common import CONT


def staircase(ctx, thr=0.30):
    st = np.zeros(ctx.C, bool)
    for c in range(ctx.C):
        if ctx.ctype[c] != CONT:
            continue
        o = ctx.obs[1:, c] & ctx.obs[:-1, c]
        if o.sum() < 2:
            continue
        st[c] = float(np.mean(np.diff(ctx.X[:, c])[o] == 0)) >= thr
    return st


def zero_grad_runs(X, obs, ctype, stair, min_len=8):
    T, C = X.shape
    M = np.zeros((T, C), bool)
    for c in range(C):
        if ctype[c] != CONT or stair[c]:
            continue
        z = np.r_[False, (np.diff(X[:, c]) == 0) & obs[1:, c] & obs[:-1, c]]
        d = np.diff(np.r_[0, z.astype(np.int8), 0])
        for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if e - s + 1 >= min_len:
                M[s - 1 : e, c] = True
    return M


def _t(meta, key, t0):
    meta.setdefault("timing", {})[key] = round(time.time() - t0, 2)
    return time.time()


def partc_types(ctx, params, meta, stair_models):

    from .part_a import channels

    if params.get("types_rule", "v28") != "v28":
        return stair_models
    ctx.ctype, ctx.levels = channels.channel_types(ctx, rule="v28")
    st = staircase(ctx)
    meta["disc_channels_v28"] = [int(c) for c in np.flatnonzero(ctx.ctype == channels.DISC)]
    meta["staircase_channels_partc"] = [int(c) for c in np.flatnonzero(st)]
    return st


def save_diag(art, tag, dg):

    if not art or not dg:
        return
    cand = np.asarray(dg["cand"], bool)
    np.savez_compressed(
        os.path.join(art, f"diag_{tag}.npz"),
        cand=np.packbits(cand, axis=None),
        shape=np.array(cand.shape),
        s_loc=np.asarray(dg["s_loc"], np.float32),
        s_blk=np.asarray(dg["s_blk"], np.float32),
    )


def cfg_tag(cfg):

    t = f"{cfg[0]}_a{int(round(float(cfg[1]) * 100)):02d}"
    if len(cfg) > 4:
        return t + f"_st{cfg[2]}_{cfg[3]}_{cfg[4]}"
    return t + (f"_st{cfg[2]}_{cfg[3]}" if len(cfg) > 3 else (f"_st{cfg[2]}" if len(cfg) > 2 else ""))


PROJECTION_SETTINGS = (
    "bypass_spike",
    "drop_types",
    "bypass_overlap",
    "bypass_stair",
    "null_long_share",
    "refine_bounds",
    "null_t_nu",
    "type_odds_per_channel",
    "judges",
    "q1_only_missing",
    "m1_fill_visible",
    "type_gate",
    "s3_rowsoft",
    "s3_rowfill",
    "s3_rowsplit",
    "d_rows",
    "d_fill",
    "nat_veto",
    "scale_detect",
)


def branch_kw(params):
    return {key: params[key] for key in PROJECTION_SETTINGS if key in params}


def cfg_kw(cfg):
    """clean_v2 keyword arguments of a configuration list"""
    return dict(
        alpha=float(cfg[1]),
        scale_mode=cfg[0],
        stair_mode=(cfg[2] if len(cfg) > 2 else None),
        mask_peel=(len(cfg) > 3 and cfg[3] == "mask"),
        writeback=(cfg[4] if len(cfg) > 4 else "soft"),
    )


def a4_limited(ctx, dev, max_segments=20000, min_len=16):

    from .part_a import chronos

    segs = [
        sg for sg in chronos.candidate_segments(ctx) if sg[2] - sg[1] >= min_len
    ]  # A4 candidates (suspicious + long missing)
    if len(segs) > max_segments:
        u = np.where(np.isfinite(ctx.u), ctx.u, 0.0)
        cu = np.vstack([np.zeros((1, ctx.C)), np.cumsum(u, 0)])
        score = np.array(
            [cu[e, c] - cu[s, c] for (c, s, e, _) in segs]
        )  # missing cells have no u (count 0)
        keep = np.argsort(-score, kind="stable")[:max_segments]
        segs = [segs[i] for i in sorted(keep)]
    ch = chronos.bidirectional(ctx, dev, segments=segs)
    return round_a4(ctx, ch), len(segs)


def round_a4(ctx, ch, unit=1e-4):

    from .part_a.chronos import Z90, EPS

    r = lambda a: np.round(np.asarray(a, np.float64) / unit) * unit
    q05, q50, q95 = r(ch["q05"]), r(ch["q50"]), r(ch["q95"])
    fin = np.isfinite(ch["dev"])
    with np.errstate(invalid="ignore"):
        dev = np.where(fin, (ctx.X - q50) / np.maximum((q95 - q05) / Z90, EPS), np.nan)
    out = dict(ch)
    out.update(q05=q05, q50=q50, q95=q95, dev=dev, Xtilde=r(ch["Xtilde"]))
    out["info"] = dict(ch["info"], rounded=unit)
    return out


def update_pi_v2(ctx, r1, include_peeled=False):
    """A7 with Part C v2: cells of accepted segments pi = 1 - p_j; other observed cells: local fdr of |z_blk| (cross-fitted
    structural residual on its local scale) against the same statistic on validation anchors; missing cells 0
    """
    from .part_a.lfdr import local_fdr

    z = np.abs(np.nan_to_num(r1["R"]["z_blk"]))
    pi = np.zeros((ctx.T, ctx.C))
    for c in range(ctx.C):
        o = ctx.obs[:, c]
        if not o.any():
            continue
        nul = z[ctx.val_anchor[:, c] & o, c]
        pi[o, c] = np.minimum(1.0, local_fdr(z[o, c], null_values=nul if nul.size >= 32 else None))
    if include_peeled:
        for sg, p in r1.get("peeled", []):  # (their cells are corrected / masked in the final round)
            pi[sg.s : sg.e, sg.c] = np.where(
                ctx.obs[sg.s : sg.e, sg.c], np.minimum(pi[sg.s : sg.e, sg.c], 1.0 - p), 0.0
            )
    for sg, p, a in zip(r1["segs"], r1["p"], r1["acc"]):
        if a:
            pi[sg.s : sg.e, sg.c] = np.where(ctx.obs[sg.s : sg.e, sg.c], 1.0 - p, 0.0)
    pi[~ctx.obs] = 0.0
    return pi


def run_partc_saved(dirty, ts, params, rid, meta, art):

    import torch

    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    from .part_a import channels
    from .part_b import hvae
    from .part_c.predict import color_subsets
    from .part_c2 import engine

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    rho_peel = float(params.get("rho_peel", 0.3))
    t_all = time.time()
    ctx, R0 = prep.prepare(dirty, ts, rid, params, with_rpca=False)
    meta["timing"] = dict(ctx.meta.get("timing", {}))
    ctx.ctype, ctx.levels = channels.channel_types(ctx, rule="v28")
    ctx.group, ctx.groups, ctx.isolated, ctx.partners = channels.grouping(ctx)
    stair = staircase(ctx)
    kind = "r2s"
    st = np.load(os.path.join(art, f"state_{kind}.npz"))
    ctx.pi, ctx.train_anchor, ctx.val_anchor, ctx.w_val, ctx.fold = (
        st["pi1"],
        st["train_anchor"],
        st["val_anchor"],
        st["w_val"],
        st["fold"],
    )
    ctx.vol_bin = st["vol_bin"] if st["vol_bin"].size else None
    M1, gb2, gl2 = st["M1"], st["g_blk"], st["g_loc"]
    models2 = []
    names = ["model_r2_seed1", "model_r2_seed2"]
    for nm in names:
        margs = json.load(open(os.path.join(art, nm + "_args.json")))
        sd = torch.load(os.path.join(art, nm + ".pt"), map_location=dev)
        models2.append(hvae.build_from_state(sd, **margs).to(dev).eval())
    subsets = color_subsets(ctx.partners, ctx.C)
    from .part_c.predict import rolling_predict
    from .part_c2.predict2 import local_predict

    def preds2(Xs, M):
        Xin = np.where(M, np.nan, Xs)
        return rolling_predict(models2, Xin, M, dev, subsets), local_predict(
            models2, Xin, M, dev, subsets
        )

    if params.get("m1_no_zerograd"):
        from .part_c2.m1mask import no_zerograd

        M1 = no_zerograd(M1, ctx.obs, ctx.pi)
        gb2, gl2 = preds2(ctx.X, M1)
        meta["m1_no_zerograd"] = int(st["M1"].sum() - M1.sum())
    fill_fn = None
    if params.get("fill"):
        from .part_c2.fill import fill_predict

        fill_fn = lambda Xs, H: fill_predict(models2, Xs, H, dev)
        meta["fill"] = True
    odds_fn = None
    if kind == "r2s" and os.path.exists(
        os.path.join(art, "a6_judged.pkl")
    ):  # S3: A6 posterior-odds multipliers
        import pickle
        from .part_a import attrib

        judged = pickle.load(open(os.path.join(art, "a6_judged.pkl"), "rb"))
        if params.get("a6_odds"):
            attrib.ODDS_CORRECTED, attrib.ODDS_KEEP = float(params["a6_odds"][0]), float(
                params["a6_odds"][1]
            )
            meta["a6_odds"] = [attrib.ODDS_CORRECTED, attrib.ODDS_KEEP]
        odds_fn = attrib.make_odds_fn(judged) if judged else None
    pb = None
    if params.get("pullback_ens"):
        from .part_c2.pullback_ens import make_ens

        pb = fill_fn = make_ens(ctx, params, art, models2, kind, dev, subsets, stair, fill_fn, meta, M1)
    elif params.get("pullback_select"):
        from .core_s3 import make_pullback

        pb = fill_fn = make_pullback(ctx, params, art, models2, kind, dev, subsets, stair, fill_fn, meta)
    v38 = None
    if kind == "r2s":
        from .core_s3 import V38

        v38 = V38.make(ctx, params, models2, subsets, dev, gb2, gl2, M1, preds2, fill_fn, R0, meta)
    main = None
    for cfg in params.get("configs") or []:
        tag = cfg_tag(cfg)
        tv = time.time()
        dg = {} if tag == params.get("diag_tag") else None
        if pb is not None:
            pb.begin(params.get("pullback_missing", "bucket") == "select")
        o = (v38.clean if v38 is not None else engine.clean_v2)(
            ctx,
            gb2,
            gl2,
            M1,
            stair,
            R0,
            preds2,
            rho_peel=rho_peel,
            meta={},
            art=art,
            tag=tag,
            diag=dg,
            odds_fn=odds_fn,
            fill_fn=fill_fn,
            fill_types=params.get("fill_types"),
            pred_select=bool(params.get("pred_select")),
            stair_return_b=bool(params.get("stair_return_b")),
            **cfg_kw(cfg),
            **branch_kw(params),
        )
        if pb is not None:
            pb.end(o, art, tag)
        if params.get("s6"):
            from .part_c2.s6_stuck_mis import apply as _s6
            from .part_c2.fill import fill_predict as _fp6

            _xm = None
            if params.get("d_mis"):
                from .part_c2.trackA_fill import mis_extra as _dmx

                _xm = _dmx(params["d_mis"], (lambda Xs, H: _fp6(models2, Xs, H, dev)))
            o["Y"], o["flags"] = _s6(
                ctx,
                o["Y"],
                o["flags"],
                (lambda Xs, H: _fp6(models2, Xs, H, dev)),
                M1,
                stair,
                art,
                params["s6"],
                meta,
                extra_mis=_xm,
            )
        if (
            params.get("scale_detect")
            and fill_fn is not None
            and (params["scale_detect"] if isinstance(params["scale_detect"], dict) else {}).get(
                "where", "core"
            )
            == "core"
        ):
            from .part_c2.scale_detect import (
                run_engine as _sd,
            )

            o["Y"], o["flags"], _sdi = _sd(
                params["scale_detect"],
                ctx,
                o["Y"],
                o["flags"],
                M1,
                o.get("g_blk", gb2),
                fill_fn,
                art,
                None,
                o.get("segs", []),
                o.get("acc", []),
                None,
                bool(params.get("q1_only_missing")),
            )
            o["summary"].setdefault("v41", {})["scale_detect"] = _sdi
        save_diag(art, tag, dg)
        np.save(os.path.join(art, f"repaired_{tag}.npy"), o["Y"])
        np.save(os.path.join(art, f"flags_{tag}.npy"), o["flags"])
        meta.setdefault("configs", {})[tag] = o["summary"]
        meta["timing"][f"cfg_{tag}_s"] = round(time.time() - tv, 2)
        main = main or o
    meta["timing"]["total_s"] = round(time.time() - t_all, 2)
    return main["Y"], main["flags"], meta
