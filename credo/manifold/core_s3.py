import copy
import json
import os
import time

import numpy as np

from . import prep
from . import core_v2 as V2


def run_s3v2(dirty, ts, params, rid, meta, art):
    import torch
    from .part_c.predict import no_tf32

    no_tf32()
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    from .part_a import channels, probes, lfdr, anchors, attrib
    from .part_b import train, hvae
    from .part_c.predict import color_subsets, rolling_predict
    from .part_c2.predict2 import local_predict
    from .part_c2 import engine

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    sm, al = params.get("scale_mode", "centred"), float(params.get("alpha", 0.05))
    st, mask_peel = params.get("stair_mode", "A"), params.get("peel", "corr") == "mask"
    tau_abs, rho_peel = float(params.get("tau_abs", 0.95)), float(params.get("rho_peel", 0.3))
    meta["partc"] = dict(
        scale_mode=sm,
        alpha=al,
        stair_mode=st,
        peel="mask" if mask_peel else "corr",
        rho_peel=rho_peel,
        tau_abs=tau_abs,
    )
    t = time.time()
    t_all = t
    if art:
        os.makedirs(art, exist_ok=True)
    ctx, R0 = prep.prepare(dirty, ts, rid, params)
    meta["timing"] = dict(ctx.meta.get("timing", {}))
    ctx.ctype, ctx.levels = channels.channel_types(ctx)
    ctx.group, ctx.groups, ctx.isolated, ctx.partners = channels.grouping(ctx)
    ctx.Z, ctx.u = probes.probes(ctx)
    from .core import part_a as _part_a

    _part_a(ctx, rid, tau_abs, meta, None, "0")  # A1-A3 + A5 exactly as S2 (core.run_s1_s2)
    t = V2._t(meta, "partA13_s", t)
    ch, nseg = V2.a4_limited(ctx, dev)
    dz = probes.robust_z(np.abs(ch["dev"]), ctx.obs & np.isfinite(ch["dev"]))
    ok = np.isfinite(dz) & ctx.obs
    ctx.u = np.where(ok, np.maximum(ctx.u, dz), ctx.u)
    _part_a(ctx, rid, tau_abs, meta, art, "0")  # pi^(0) recomputed after A4, anchors re-made
    Xtilde = ch["Xtilde"]
    meta["chronos"] = dict(ch["info"], n_selected=nseg)
    t = V2._t(meta, "A4_s", t)
    stair = V2.staircase(ctx)
    meta["staircase_channels"] = np.flatnonzero(stair).tolist()
    M0 = ~ctx.obs | (ctx.pi == 0) | V2.zero_grad_runs(ctx.X, ctx.obs, ctx.ctype, stair)
    # ---- round 1: fold models (step 7)
    margs_p = os.path.join(art, "model_args_s3v2.json") if art else None
    reuse = (
        bool(params.get("reuse_r1"))
        and art
        and os.path.exists(margs_p)
        and all(os.path.exists(os.path.join(art, f"model_r1_fold{f}.pt")) for f in (0, 1))
    )
    models = []
    if reuse:
        margs = json.load(open(margs_p))
        for f in (0, 1):
            sd = torch.load(os.path.join(art, f"model_r1_fold{f}.pt"), map_location=dev)
            models.append(hvae.build_from_state(sd, **margs[f]).to(dev).eval())
    else:
        margs = []
        for f in (0, 1):
            allowed = (ctx.fold[:, None] == f) & ctx.obs & ~ctx.val_anchor & ~M0
            Xt = np.where(ctx.fold[:, None] == f, Xtilde, np.nan)
            m, info = train.train_model(ctx, allowed, ctx.pi, f"round1_fold{f}", dev, Xtilde=Xt)
            models.append(m)
            margs.append(info.get("model_args"))
            if art:
                torch.save(m.state_dict(), os.path.join(art, f"model_r1_fold{f}.pt"))
        if art and all(a is not None for a in margs):
            json.dump(
                margs,
                open(margs_p, "w"),
                default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o),
            )
    meta["reused_r1"] = bool(reuse)
    t = V2._t(meta, "train_r1_s", t)
    subsets = color_subsets(ctx.partners, ctx.C)
    full = {}

    def preds1(Xs, M):
        Xin = np.where(M, np.nan, Xs)
        gb = [rolling_predict(m, Xin, M, dev, subsets) for m in models]
        gl = [local_predict(m, Xin, M, dev, subsets) for m in models]
        if not full:  # first call = dirty series with M0: both fold models' g_blk
            full.update(gA=gb[0], gB=gb[1])
        sel = ctx.fold[:, None] == 0
        return np.where(sel, gb[1], gb[0]), np.where(sel, gl[1], gl[0])

    gb, gl = preds1(ctx.X, M0)
    # ---- round 1: Part C v2 (step 8), recorded for A6 (peeled segments and their corrections)
    with attrib.Round1Recorder() as rec:
        r1 = engine.clean_v2(
            ctx,
            gb,
            gl,
            M0,
            stair,
            R0,
            preds1,
            alpha=al,
            rho_peel=rho_peel,
            meta={},
            art=None,
            tag="r1",
            scale_mode=sm,
            stair_mode=st,
            mask_peel=mask_peel,
        )
    meta["round1"] = r1["summary"]
    if art:
        np.save(os.path.join(art, "repaired_r1.npy"), r1["Y"])
    t = V2._t(meta, "round1_s", t)
    sc = attrib.fold_scales(ctx, full["gA"], full["gB"])
    meta["scales"] = {k: np.round(v, 5).tolist() for k, v in sc.items()}
    # ---- A6 (step 9)
    judged = []
    if params.get("a6", True):
        judged, a6info = attrib.run_a6(
            ctx, r1, rec, full["gA"], full["gB"], gb, ch, sc, rid, params, art
        )
        meta["A6"] = a6info
    else:
        meta["A6"] = dict(skipped=True)
    t = V2._t(meta, "A6_s", t)
    if params.get("stop_after") == "A6":
        meta["timing"]["total_s"] = round(time.time() - t_all, 2)
        return r1["Y"], r1["flags"], meta
    del ch
    # ---- A7 (step 10): cross-fitted pi^(1), A6 on top, anchors re-selected
    pi1 = V2.update_pi_v2(ctx, r1)
    if params.get("a7_peeled"):
        for d in rec.peeled:
            sg, p = d["seg"], d["p"]
            if np.isfinite(p):
                pi1[sg.s : sg.e, sg.c] = np.where(ctx.obs[sg.s : sg.e, sg.c], 1.0 - p, 0.0)
    pi1, pinfo = attrib.apply_pi(pi1, ctx.obs, judged)
    ctx2 = copy.copy(ctx)
    ctx2.pi = pi1
    ctx2.abs_clean = lfdr.absolute_clean(pi1, ctx.obs, tau_abs=tau_abs)
    for k, v in anchors.make_anchors(ctx2, rid).items():
        setattr(ctx2, k, v)
    ctx2.fold = ctx.fold.copy()  # #40: 2048-blocks kept for the nulls / regions
    meta["A7"] = dict(
        pi1_mean=float(pi1[ctx.obs].mean()),
        abs_clean_frac=float(ctx2.abs_clean.mean()),
        val_anchor_frac=float(ctx2.val_anchor.mean()),
        a6_pi=pinfo,
        a7_peeled=bool(params.get("a7_peeled", False)),
    )
    if art:
        np.save(os.path.join(art, "pi_1.npy"), pi1.astype(np.float32))
    M1 = ~ctx.obs | (pi1 == 0) | V2.zero_grad_runs(ctx.X, ctx.obs, ctx.ctype, stair)
    # ---- round 2: two-seed full models (step 11)
    models2 = []
    n2 = int(params.get("r2_seeds", 2))
    off = int(params.get("r2_seed_offset", 0))
    for k in range(1, n2 + 1):
        m, info = train.train_model(
            ctx2, ctx.obs & ~ctx2.val_anchor & ~M1, pi1, f"round2_seed{k + off}", dev, Xtilde=Xtilde
        )
        models2.append(m)
        if art:
            torch.save(m.state_dict(), os.path.join(art, f"model_r2_seed{k}.pt"))
            json.dump(
                info["model_args"],
                open(os.path.join(art, f"model_r2_seed{k}_args.json"), "w"),
                default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o),
            )
    t = V2._t(meta, "train_r2_s", t)

    def preds2(Xs, M):
        Xin = np.where(M, np.nan, Xs)
        return rolling_predict(models2, Xin, M, dev, subsets), local_predict(
            models2, Xin, M, dev, subsets
        )

    gb2, gl2 = preds2(ctx.X, M1)
    if n2 > 2 and art:
        Xin = np.where(M1, np.nan, ctx.X)
        np.savez(
            os.path.join(art, "state_r2s_s2.npz"),
            g_blk=rolling_predict(models2[:2], Xin, M1, dev, subsets),
            g_loc=local_predict(models2[:2], Xin, M1, dev, subsets),
        )
    # ---- final Part C with the A6 posterior-odds multipliers (step 12)
    if params.get("a6_odds"):
        attrib.ODDS_CORRECTED, attrib.ODDS_KEEP = float(params["a6_odds"][0]), float(
            params["a6_odds"][1]
        )
    odds_fn = attrib.make_odds_fn(judged) if judged else None
    if art:
        np.savez(
            os.path.join(art, "state_r2s.npz"),
            pi1=pi1,
            train_anchor=ctx2.train_anchor,
            val_anchor=ctx2.val_anchor,
            w_val=ctx2.w_val,
            fold=ctx2.fold,
            M1=M1,
            g_blk=gb2,
            g_loc=gl2,
            vol_bin=(ctx2.vol_bin if getattr(ctx2, "vol_bin", None) is not None else np.zeros(0)),
        )
        try:
            import pickle

            pickle.dump(judged, open(os.path.join(art, "a6_judged.pkl"), "wb"))
        except Exception as e:
            meta["a6_judged_save_error"] = repr(e)
    fill_fn = None
    if params.get("fill"):
        from .part_c2.fill import fill_predict

        fill_fn = lambda Xs, H: fill_predict(models2, Xs, H, dev)
    cfgs = params.get("configs") or [[sm, al, st, "mask" if mask_peel else "corr", "soft"]]
    r2 = None
    for cfg in cfgs:
        tag = V2.cfg_tag(cfg)
        o = engine.clean_v2(
            ctx2,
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
            odds_fn=odds_fn,
            fill_fn=fill_fn,
            fill_types=params.get("fill_types"),
            pred_select=bool(params.get("pred_select")),
            stair_return_b=bool(params.get("stair_return_b")),
            **V2.cfg_kw(cfg),
            **V2.branch_kw(params),
        )
        if art:
            np.save(os.path.join(art, f"repaired_{tag}.npy"), o["Y"])
            np.save(os.path.join(art, f"flags_{tag}.npy"), o["flags"])
        meta.setdefault("configs", {})[tag] = o["summary"]
        r2 = r2 or o
    meta.update(r2["summary"])
    meta["A6_odds"] = odds_fn.log if odds_fn is not None else []
    V2._t(meta, "round2_s", t)
    if art:
        np.save(os.path.join(art, "repaired_main.npy"), r2["Y"])
        np.save(os.path.join(art, "flags_main.npy"), r2["flags"])
        json.dump(
            [
                dict(
                    c=int(g.c),
                    s=int(g.s),
                    e=int(g.e),
                    type=g.type,
                    lfdr=float(l),
                    p=float(pp),
                    accepted=bool(a),
                )
                for g, l, pp, a in zip(r2["segs"], r2["lfdr"], r2["p"], r2["acc"])
            ],
            open(os.path.join(art, "segments_main.json"), "w"),
        )
    meta["timing"]["total_s"] = round(time.time() - t_all, 2)
    if torch.cuda.is_available():
        meta["gpu_peak_mib"] = int(torch.cuda.max_memory_reserved() / 2**20)
    return r2["Y"], r2["flags"], meta


V38_KEYS = ("pert_seed", "e1_ensemble", "t2_tau", "t4_tau")
PERT_REL = 1e-6


class V38:

    @staticmethod
    def make(ctx, params, models2, subsets, dev, gb2, gl2, M1, preds2, fill_fn, R0, meta):
        if not any(params.get(k) is not None and params.get(k) is not False for k in V38_KEYS):
            return None
        return V38(ctx, params, models2, subsets, dev, gb2, gl2, M1, preds2, fill_fn, R0, meta)

    def __init__(self, ctx, params, models2, subsets, dev, gb2, gl2, M1, preds2, fill_fn, R0, meta):
        from .seeds import seed_of
        from .part_c.predict import rolling_predict
        from .part_c2.predict2 import local_predict

        self.ctx = ctx
        obs = np.asarray(ctx.obs, bool)
        pi = np.asarray(ctx.pi, np.float64)
        ps = params.get("pert_seed")
        self.rng = (
            np.random.default_rng(seed_of(ctx.run_id, "v38_pert", int(ps))) if ps is not None else None
        )
        t2, t4 = params.get("t2_tau"), params.get("t4_tau")
        self.low2 = (obs & (pi < float(t2))) if t2 is not None else None
        self.low4 = (obs & (pi < float(t4))) if t4 is not None else None
        self.e1 = bool(params.get("e1_ensemble"))
        self.R0 = R0
        if self.low4 is not None:  # T4: R0 with the low-pi cells treated as missing
            Xr = np.where(self.low4, np.nan, np.asarray(ctx.X_raw, np.float64))
            R0t = prep.bench_r0(Xr)
            allm = ~np.isfinite(Xr).any(0)
            R0t[:, allm] = np.asarray(R0, np.float64)[
                :, allm
            ]  # every observed cell low-pi: keep R0 (no linear evidence)
            self.R0 = R0t
        M = M1 if self.low2 is None else (M1 | self.low2)
        if self.e1:

            def mk(m):
                def pr(Xs, Mm):
                    Xin = np.where(Mm, np.nan, Xs)
                    return rolling_predict([m], Xin, Mm, dev, subsets), local_predict(
                        [m], Xin, Mm, dev, subsets
                    )

                ff = None
                if fill_fn is not None:
                    from .part_c2.fill import fill_predict

                    ff = lambda Xs, H: fill_predict([m], Xs, H, dev)
                return pr, ff

            base = [mk(m) for m in models2]
        else:
            base = [(preds2, fill_fn)]
        self.arms = []
        for pr, ff in base:
            gb, gl = pr(ctx.X, M) if (self.e1 or self.low2 is not None) else (gb2, gl2)
            if self.low4 is not None and ff is not None:
                ff = lambda Xs, H, f=ff: f(Xs, np.asarray(H, bool) | self.low4)
            if self.rng is not None:
                pr = lambda Xs, Mm, f=pr: tuple(self.pert(g) for g in f(Xs, Mm))
                ff = (lambda Xs, H, f=ff: self.pert(f(Xs, H))) if ff is not None else None
                gb, gl = self.pert(gb), self.pert(gl)
            self.arms.append((gb, gl, M, pr, ff))
        meta["v38"] = dict(
            pert_seed=ps,
            pert_rel=PERT_REL if ps is not None else None,
            e1_ensemble=self.e1,
            n_arms=len(self.arms),
            t2_tau=t2,
            t4_tau=t4,
            t2_cells=int(self.low2.sum()) if self.low2 is not None else None,
            t2_new_cells=int((self.low2 & ~M1).sum()) if self.low2 is not None else None,
            t4_cells=int(self.low4.sum()) if self.low4 is not None else None,
            obs_cells=int(obs.sum()),
        )

    def pert(self, g):
        g = np.asarray(g, np.float64)
        f = np.isfinite(g)
        n = np.maximum(f.sum(0), 1)
        sc = np.sqrt(
            (np.where(f, g, 0.0) ** 2).sum(0) / n
        )  # per-channel RMS of the prediction (scaled units)
        return g + PERT_REL * sc[None, :] * self.rng.standard_normal(g.shape)

    def clean(self, ctx, g_blk, g_loc, M0, stair, R0, preds, fill_fn=None, tag="main", **kw):

        from .part_c2 import engine
        from .part_c2 import writeback as wb

        outs = []
        wb.AS_MISSING = self.low4
        try:
            for k, (gb, gl, M, pr, ff) in enumerate(self.arms):
                t = tag if len(self.arms) == 1 else f"{tag}_e1s{k + 1}"
                outs.append(engine.clean_v2(ctx, gb, gl, M, stair, self.R0, pr, fill_fn=ff, tag=t, **kw))
        finally:
            wb.AS_MISSING = None
        if len(outs) == 1:
            return outs[0]
        Y = sum(o["Y"] for o in outs) / len(outs)
        obs = np.asarray(ctx.obs, bool)
        flags = np.logical_or.reduce([o["flags"] for o in outs]) | (obs & (Y != ctx.X_raw))
        summ = dict(outs[0]["summary"])
        summ["e1_seeds"] = [o["summary"] for o in outs]
        summ["modified_frac"] = float(flags[obs].mean())
        o = dict(outs[0])
        o.update(Y=Y, flags=flags, summary=summ)
        return o


def make_pullback(ctx, params, art, models2, kind, dev, subsets, stair, fill_fn, meta):

    from .part_c2.predict2 import local_predict
    from .part_c2.fill import fill_predict, stair_set
    from .part_c2 import pullback as PB

    if fill_fn is None:
        fill_fn = lambda Xs, H: fill_predict(models2, Xs, H, dev)
    if kind == "r2x":

        def loc_fn(Xs, M):
            Xin = np.where(M, np.nan, Xs)
            gl = [local_predict(m, Xin, M, dev, subsets) for m in models2]
            return np.where(ctx.fold[:, None] == 0, gl[1], gl[0])

    else:

        def loc_fn(Xs, M):
            return local_predict(models2, np.where(M, np.nan, Xs), M, dev, subsets)

    obs = np.asarray(ctx.obs, bool)
    low = obs & (np.asarray(ctx.pi, np.float64) < PB.LOW_THR)
    jp = PB.judges_path(params, art)
    lj, used = PB.judges_low(jp, ctx.X.shape)
    n_pi = int(low.sum())
    if lj is not None:
        low = low | (lj & obs)
    info = dict(
        judges_path=jp, judges=used, low_pi_cells=n_pi, missing=params.get("pullback_missing", "bucket")
    )
    sel = PB.PullbackSelector(
        ctx,
        fill_fn,
        loc_fn,
        stair_set(ctx, stair),
        low=low,
        n_iter=int(params.get("pullback_rob_iters", 3)),
        info=info,
        use_lin=bool(params.get("pullback_lin", True)),
        cands=params.get("pullback_candidates"),
    )
    meta["pullback"] = dict(sel.base_info)
    return sel
