"""Self-supervised linear, periodic and VAE candidates, fit on trusted intervals."""

import json, os, time
import numpy as np
from .manifold.part_c2 import s2_manifold as SM, selfcheck_common as SC
from .manifold.prep import robust_params

N_HOLE = 48
N_BATCH = 3
FILL_K = (8, 16, 32, 64)
MAN = ("ML", "MP", "VAE")


def candidates(X, rel, state, judges, segments, folder):
    t0 = time.time()
    obs = np.isfinite(X)
    pi1 = state["pi1"]
    M1 = state["M1"].astype(bool)
    med, scale = robust_params(X, obs)
    gb_raw = state["g_blk"] * scale + med
    l3 = judges["lfdr_J3"]
    acc = SC.accepted_from_segments(str(segments), *X.shape)
    folder.mkdir(parents=True, exist_ok=True)
    T, C = X.shape
    tr = SC.trusted_mask(X, pi1, acc, l3, M1)
    fitok = obs & ~M1
    med, sd = SM.standardize(X, tr, obs)
    Z = (X - med) / sd
    Zv = (gb_raw - med) / sd
    F = SC.plan(X, tr, "hole", rel, n_per=N_HOLE)
    per_c = {}
    for f in F:
        per_c.setdefault(f.c, []).append((f.c, f.s, f.e))
    batches = [[] for _ in range(N_BATCH)]
    for c, hs in per_c.items():
        for i, h in enumerate(hs):
            batches[i % N_BATCH].append(h)
    # periodic channels (on the fit cells of the full series)
    per = {}
    for c in range(C):
        P, r = SM.acf_period(Z[:, c], fitok[:, c])
        if P >= 4 and r >= SM.ACF_MIN and T // P >= 4:
            per[c] = (P, r)
    E = {}  # name -> [sse(4,C), n(4,C), nh(4,C)]

    def add(name, pred, holes):
        s, n, nh = SM.hole_sse(pred, Z, holes, C)
        if name not in E:
            E[name] = [s, n, nh]
        else:
            E[name][0] += s
            E[name][1] += n
            E[name][2] += nh

    for bi, holes in enumerate(batches):
        if not holes:
            continue
        H = np.zeros((T, C), bool)
        for c, s, e in holes:
            H[s:e, c] = True
        okb = fitok & ~H
        add("VAE", Zv, holes)
        add("lin", SM.lin_fill(Z, okb), holes)
        for d in SM.D_GRID:
            mdl = SM.LinModel(Z, okb, d, seed=bi)
            for k in mdl.ks():
                add(f"MLloo_d{d}_k{k}", mdl.loo(Z, okb, k), holes)
            for k in FILL_K:
                if k <= mdl.kmax:
                    add(f"MLfill_d{d}_k{k}", mdl.fill(Z, okb, k), holes)
        for c, (P, r) in per.items():
            try:
                pm = SM.PerModel(Z[:, c], okb[:, c], P, seed=bi)
            except Exception:
                continue
            hc = [h for h in holes if h[0] == c]
            for k in pm.ks():
                pr = np.full((T, C), np.nan)
                pr[:, c] = pm.predict(Z[:, c], okb[:, c], k)
                add(f"MP_k{k}", pr, hc)
    t1 = time.time()

    # ---- choices
    def mse(name, b=None, c=None):
        s, n, _ = E[name]
        ss = s if b is None else s[[b]]
        nn = n if b is None else n[[b]]
        if c is not None:
            ss, nn = ss[:, c], nn[:, c]
        tot = nn.sum()
        return float(ss.sum() / tot) if tot > 0 else np.nan

    loo_names = [nm for nm in E if nm.startswith("MLloo_")]
    fill_names = [nm for nm in E if nm.startswith("MLfill_")]
    mp_names = [nm for nm in E if nm.startswith("MP_")]
    ml_cfg, mp_k = {}, {}
    for c in range(C):
        v = [(mse(nm, c=c), nm) for nm in loo_names]
        v = [x for x in v if np.isfinite(x[0])]
        ml_cfg[c] = min(v)[1] if v else "MLloo_d0_k1"
        if c in per:
            v = [(mse(nm, c=c), nm) for nm in mp_names if E[nm][1][:, c].sum() > 0]
            v = [x for x in v if np.isfinite(x[0])]
            if v:
                mp_k[c] = int(min(v)[1].split("_k")[1])
    fill_cfg = {}
    for c in range(C):
        for b in range(4):
            v = [(mse(nm, b, c), nm) for nm in fill_names]
            v = [x for x in v if np.isfinite(x[0])]
            if v:
                fill_cfg[f"{c},{b}"] = min(v)[1]
    # ---- final fits (holes visible): M-L per needed d, LOO with the per-channel (d, k)
    pred_ml = np.full((T, C), np.nan)
    models = {}
    for d in SM.D_GRID:
        models[d] = SM.LinModel(Z, fitok, d, seed=99)
        np.savez_compressed(
            os.path.join(folder, f"ml_model_d{d}.npz"),
            mu=models[d].mu,
            V=models[d].V[:, :64],
            lam=models[d].lam,
            d=d,
            C=C,
            kmax=models[d].kmax,
        )
    for c in range(C):
        _, dd, kk = ml_cfg[c].split("_")
        d, k = int(dd[1:]), int(kk[1:])
        pred_ml[:, c] = models[d].loo(Z, fitok, k, channels=[c])[:, c]
    pred_mp = np.full((T, C), np.nan)
    for c, k in mp_k.items():
        try:
            pm = SM.PerModel(Z[:, c], fitok[:, c], per[c][0], seed=99)
            pred_mp[:, c] = pm.predict(Z[:, c], fitok[:, c], k, block=16)
        except Exception:
            pass
    # ---- per channel: chosen errors (normalised MSE, unit sd_c^2) and the detection manifold (4-15 bucket)
    err = {
        "ML": np.full((4, C), np.nan),
        "MP": np.full((4, C), np.nan),
        "VAE": np.full((4, C), np.nan),
        "lin": np.full((4, C), np.nan),
        "MLfill": np.full((4, C), np.nan),
    }
    for c in range(C):
        for b in range(4):
            err["ML"][b, c] = mse(ml_cfg[c], b, c)
            err["VAE"][b, c] = mse("VAE", b, c)
            err["lin"][b, c] = mse("lin", b, c)
            if f"{c},{b}" in fill_cfg:
                err["MLfill"][b, c] = mse(fill_cfg[f"{c},{b}"], b, c)
            if c in mp_k:
                err["MP"][b, c] = mse(f"MP_k{mp_k[c]}", b, c)
    det = np.zeros(C, np.int8)
    for c in range(C):
        v = [(err[m][1, c], i) for i, m in enumerate(MAN)]
        v = [x for x in v if np.isfinite(x[0])]
        det[c] = min(v)[1] if v else 2
    preds = {0: pred_ml, 1: pred_mp, 2: (gb_raw - med) / sd}
    pred_det = np.stack([preds[int(det[c])][:, c] for c in range(C)], 1)
    pred_det = np.where(np.isfinite(pred_det), pred_det, pred_ml)
    # ML vs VAE (all buckets pooled, channel hole cells)
    ml_all = np.array([mse(ml_cfg[c], c=c) for c in range(C)])
    vae_all = np.array([mse("VAE", c=c) for c in range(C)])
    ml_beats = np.isfinite(ml_all) & np.isfinite(vae_all) & (ml_all <= 0.8 * vae_all)

    # ---- write (raw units)
    def raw(p):
        return p * sd + med

    def zres(p):
        r = np.where(obs, X - raw(p), np.nan)
        s = np.ones(C)
        for c in range(C):
            v = r[tr[:, c], c]
            v = v[np.isfinite(v)]
            if v.size > 8:
                s[c] = max(1.4826 * np.median(np.abs(v - np.median(v))), 1e-12 * max(1.0, abs(med[c])))
        return r, r / s, s

    o = str(folder)
    for nm, p in (("ml", pred_ml), ("mp", pred_mp), ("det", pred_det)):
        r, z, s = zres(p)
        extra = {}
        if nm == "ml":
            extra = dict(
                d=np.array([int(ml_cfg[c].split("_")[1][1:]) for c in range(C)]),
                k=np.array([int(ml_cfg[c].split("_")[2][1:]) for c in range(C)]),
                beats_cell=np.array(bool(ml_beats.sum() > C / 2)),
                beats=ml_beats,
                C=np.array(C),
            )
            for (
                dd_,
                md_,
            ) in models.items():  # the final fits travel with ml.npz (the sandbox only sees mc_<k>.npz)
                extra.update(
                    {
                        f"mu_d{dd_}": md_.mu,
                        f"V_d{dd_}": md_.V[:, :64],
                        f"lam_d{dd_}": md_.lam,
                        f"kmax_d{dd_}": np.array(md_.kmax),
                    }
                )
        if nm == "mp":
            extra = dict(
                period=np.array([per.get(c, (0, 0))[0] for c in range(C)]),
                acf=np.array([per.get(c, (0, 0.0))[1] for c in range(C)]),
                k=np.array([mp_k.get(c, 0) for c in range(C)]),
            )
        if nm == "det":
            extra = dict(manifold=det)
        np.savez_compressed(
            os.path.join(o, f"{nm}.npz"),
            pred=raw(p).astype(np.float64),
            res=r,
            z=r / s * 1.0,
            scale=s,
            **extra,
        )
    np.savez_compressed(os.path.join(o, "std.npz"), med=med, sd=sd, trusted=tr, fitok=fitok)
    rec = dict(
        rel=rel,
        T=T,
        C=C,
        n_holes=len(F),
        seconds_holes=round(t1 - t0, 1),
        seconds=round(time.time() - t0, 1),
        periodic={int(c): [int(P), round(float(r), 3)] for c, (P, r) in per.items()},
        ml_cfg={int(c): v for c, v in ml_cfg.items()},
        mp_k={int(c): int(v) for c, v in mp_k.items()},
        fill_cfg=fill_cfg,
        det=[MAN[int(i)] for i in det],
        ml_beats_vae=ml_beats.tolist(),
        ml_beats_vae_cell=bool(ml_beats.sum() > C / 2),
        err={m: np.where(np.isfinite(v), np.round(v, 5), -1).tolist() for m, v in err.items()},
        n_cells={b: E["VAE"][1][i].tolist() for i, b in enumerate(SM.BNAMES)},
        all_mse={nm: [mse(nm, b) for b in range(4)] for nm in E},
    )
    json.dump(
        rec,
        open(os.path.join(o, "holes.json"), "w"),
        default=lambda v: None if (isinstance(v, float) and not np.isfinite(v)) else str(v),
    )
    return rec
