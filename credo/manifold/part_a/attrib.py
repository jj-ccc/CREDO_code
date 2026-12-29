import json
import os

import numpy as np

from .. import seeds
from ..common import BOUND, CONT, COUNT, DISC

N_REVIEW = 200
N_CLUSTERS = 40
P_MIN = 0.2
DIS_K = 2.0
DIS_MIN_LEN = 16
SYNC_Z = 3.0
PI_CORRECTED, PI_KEEP = 0.1, 0.9
ODDS_CORRECTED, ODDS_KEEP = 2.0, 0.5
OVERLAP = 0.5
Q_HI, Q_LO = 0.7, 0.3
SEG_TYPES = (
    "spike",
    "level",
    "ramp",
    "gain",
    "noise",
    "struct",
    "stuck",
    "shift",
    "offlevel",
    "disagree",
    "other",
)
CH_TYPES = (CONT, DISC, COUNT, BOUND)
FEATURES = (
    "log_length",
    "log1p_correction_over_sigma",
    "error_type",
    "group_sync_fraction",
    "chronos_dev_mean",
    "channel_type",
    "log_group_size",
    "log1p_fold_disagreement_over_sigma",
)


# ------------------------------------------------------------------------------------------------ round-1 recording
class Round1Recorder:
    """Context manager around the round-1 engine.clean_v2 call. Wraps part_c2.null.accept (each peeling round's segments,
    lfdr, acceptance), part_c2.writeback.full_correction2 outside finish2 (each peeled segment with the correction the
    engine wrote for it and its p at that time) and part_c2.writeback.finish2 (the final working context = the series
    after all peels). Every wrapper returns exactly the original's result. The engine imports these names at call time
    ('from .null import posterior, accept'), so patching the module attributes is enough; if the engine stops doing so
    nothing is recorded and attrib falls back to r1['segs'] (meta A6.recorder says which)."""

    def __enter__(self):
        from ..part_c2 import null, writeback

        self._null, self._wb = null, writeback
        acc0, fc0, fin0 = null.accept, writeback.full_correction2, writeback.finish2
        self._orig = (acc0, fc0, fin0)
        self.rounds, self.peeled, self.final_ctx, self._in_finish, self._p = [], [], None, False, {}

        def accept(*a, **k):
            out = acc0(*a, **k)
            segs, lf = a[0], np.asarray(a[1], np.float64)
            self._p = {(int(s.c), int(s.s), int(s.e), s.type): 1.0 - float(l) for s, l in zip(segs, lf)}
            self.rounds.append(dict(n=len(segs), n_accepted=int(np.sum(out))))
            return out

        def full_correction2(seg, *a, **k):
            out = fc0(seg, *a, **k)
            if not self._in_finish:
                self.peeled.append(
                    dict(
                        seg=seg,
                        xt=np.array(out, np.float64, copy=True),
                        p=self._p.get((int(seg.c), int(seg.s), int(seg.e), seg.type), np.nan),
                    )
                )
            return out

        def finish2(ctx, *a, **k):
            self._in_finish, self.final_ctx = True, ctx
            try:
                return fin0(ctx, *a, **k)
            finally:
                self._in_finish = False

        null.accept, writeback.full_correction2, writeback.finish2 = accept, full_correction2, finish2
        return self

    def __exit__(self, *exc):
        self._null.accept, self._wb.full_correction2, self._wb.finish2 = self._orig
        return False


# ------------------------------------------------------------------------------------------------------ sigma, phi
def fold_scales(ctx, gA, gB):
    """dict(sigma, phi (C,) pooled cross-fitted; sigma_A, phi_A, sigma_B, phi_B per fold model on its scoring fold)"""
    from ..part_c.predict import residual_stats

    obs, X = ctx.obs, ctx.X
    fold = np.asarray(ctx.fold)[:, None]
    w = getattr(ctx, "w_val", None)
    va = np.asarray(ctx.val_anchor, bool)
    out = {}
    for name, g, fs in (
        ("A", gA, 1),
        ("B", gB, 0),
    ):  # f_A (trained on fold A = 0) scores fold B, and vice versa
        r = np.where(obs, X - g, 0.0)
        sig, phi, _, _ = residual_stats(r, va & (fold == fs), w=w, fallback=obs & (fold == fs))
        out[f"sigma_{name}"], out[f"phi_{name}"] = sig, phi
    gx = np.where(fold == 0, gB, gA)
    r = np.where(obs, X - gx, 0.0)
    sig, phi, _, _ = residual_stats(r, va, w=w, fallback=obs)
    for c in range(ctx.C):  # no usable cell -> MAD of all observed residuals -> 1
        if not (np.isfinite(sig[c]) and sig[c] > 0):
            v = r[obs[:, c], c]
            m = 1.4826 * float(np.median(np.abs(v - np.median(v)))) if v.size else np.nan
            sig[c] = m if np.isfinite(m) and m > 0 else 1.0
    out["sigma"], out["phi"] = sig, np.clip(np.nan_to_num(phi), 0.0, 0.95)
    return out


# ------------------------------------------------------------------------------------------------------ candidates
def _runs(m):
    d = np.diff(np.concatenate(([0], m.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def round1_pool(ctx, r1, rec=None):
    """all round-1 non-clean segments: list of dict(seg, p, xhat_raw (L,) or None, peeled). Peeled ones (recorder) first,
    with their p at peeling and the engine's correction; then final-round segments not already peeled (xhat computed
    lazily by kind1_candidates)."""
    pool, seen = [], set()
    for d in rec.peeled if rec is not None else []:
        sg = d["seg"]
        key = (int(sg.c), int(sg.s), int(sg.e))
        if key in seen:
            continue
        seen.add(key)
        pool.append(dict(seg=sg, p=float(d["p"]), xhat_raw=d["xt"], peeled=True))
    for sg, p in zip(r1["segs"], r1["p"]):
        if (int(sg.c), int(sg.s), int(sg.e)) in seen:
            continue
        pool.append(dict(seg=sg, p=float(p), xhat_raw=None, peeled=False))
    return pool


def kind1_candidates(ctx, r1, rec=None, p_min=P_MIN):
    from ..part_c2.writeback import full_correction2

    cw = rec.final_ctx if (rec is not None and rec.final_ctx is not None) else ctx
    out = []
    for d in round1_pool(ctx, r1, rec):
        sg, p = d["seg"], d["p"]
        if not (np.isfinite(p) and p >= p_min):
            continue
        c, s, e = int(sg.c), int(sg.s), int(sg.e)
        xr = d["xhat_raw"]
        if xr is None:
            xr = full_correction2(sg, cw, r1["g_blk"], r1["g_loc"], r1["R"]["r_blk"], r1["R"]["cand"])
        xh = (np.asarray(xr, np.float64) - ctx.med[c]) / ctx.q[c]
        o = ctx.obs[s:e, c] & np.isfinite(xh) & np.isfinite(ctx.X[s:e, c])
        if not o.any():
            continue
        dx = np.where(o, ctx.X[s:e, c] - xh, 0.0)
        out.append(
            dict(
                kind=1,
                c=c,
                s=s,
                e=e,
                type=str(sg.type),
                p=float(p),
                peeled=bool(d["peeled"]),
                influence=float(p * np.sum(dx**2)),
                xhat=np.where(o, xh, np.nan),
            )
        )
    return out


def kind2_candidates(ctx, gA, gB, g_cross, sigma, k=DIS_K, min_len=DIS_MIN_LEN):
    out = []
    d = np.abs(gA - gB)
    for c in range(ctx.C):
        flag = ctx.obs[:, c] & np.isfinite(d[:, c]) & (d[:, c] > k * sigma[c])
        for s, e in zip(*_runs(flag)):
            if e - s < min_len:
                continue
            dd = gA[s:e, c] - gB[s:e, c]
            out.append(
                dict(
                    kind=2,
                    c=int(c),
                    s=int(s),
                    e=int(e),
                    type="disagree",
                    p=float("nan"),
                    peeled=False,
                    influence=float(np.sum(dd**2)),
                    xhat=np.asarray(g_cross[s:e, c], np.float64).copy(),
                )
            )
    return out


def rank(cands, n=N_REVIEW):
    order = sorted(
        range(len(cands)),
        key=lambda i: (-cands[i]["influence"], cands[i]["kind"], cands[i]["c"], cands[i]["s"]),
    )
    return [cands[i] for i in order[:n]]


# -------------------------------------------------------------------------------------------------------- features
def sync_fraction(ctx, c, s, e, r_cross, sigma, phi, thr=SYNC_Z):
    if ctx.groups is None or ctx.group is None:
        return 0.0
    mates = [k for k in ctx.groups[int(ctx.group[c])] if k != c]
    if not mates:
        return 0.0
    n_sync = 0
    for k in mates:
        o = ctx.obs[s:e, k]
        n = int(o.sum())
        if n == 0:
            continue
        m = float(np.mean(r_cross[s:e, k][o]))
        neff = max(1.0, n * (1.0 - phi[k]) / (1.0 + phi[k]))
        n_sync += abs(m) / max(sigma[k], 1e-12) * np.sqrt(neff) > thr
    return n_sync / len(mates)


def features(ctx, cands, gA, gB, g_cross, sigma, phi, ch_dev=None):
    """(n, F) standardized feature matrix and the raw feature table (list of dicts) of the 8 spec features"""
    n = len(cands)
    r_cross = np.where(ctx.obs, ctx.X - g_cross, 0.0)
    raw = []
    for cd in cands:
        c, s, e = cd["c"], cd["s"], cd["e"]
        L = e - s
        o = ctx.obs[s:e, c] & np.isfinite(cd["xhat"]) & np.isfinite(ctx.X[s:e, c])
        corr = float(np.sqrt(np.mean((ctx.X[s:e, c][o] - cd["xhat"][o]) ** 2))) if o.any() else 0.0
        oo = ctx.obs[s:e, c]
        dd = (gA[s:e, c] - gB[s:e, c])[oo] if oo.any() else (gA[s:e, c] - gB[s:e, c])
        dis = float(np.sqrt(np.mean(dd**2))) if dd.size else 0.0
        dv = np.asarray(ch_dev[s:e, c], np.float64) if ch_dev is not None else np.zeros(0)
        dv = dv[np.isfinite(dv)]
        gsize = len(ctx.groups[int(ctx.group[c])]) if ctx.groups is not None else 1
        raw.append(
            dict(
                length=int(L),
                correction_over_sigma=corr / sigma[c],
                error_type=cd["type"],
                group_sync_fraction=float(sync_fraction(ctx, c, s, e, r_cross, sigma, phi)),
                chronos_dev_mean=float(dv.mean()) if dv.size else 0.0,
                channel_type=int(ctx.ctype[c]) if ctx.ctype is not None else CONT,
                group_size=int(gsize),
                fold_disagreement_over_sigma=dis / sigma[c],
            )
        )
    if n == 0:
        return np.zeros((0, 6 + len(SEG_TYPES) + len(CH_TYPES))), raw
    cont = np.array(
        [
            [
                np.log(r["length"]),
                np.log1p(r["correction_over_sigma"]),
                r["group_sync_fraction"],
                r["chronos_dev_mean"],
                np.log(max(r["group_size"], 1)),
                np.log1p(r["fold_disagreement_over_sigma"]),
            ]
            for r in raw
        ],
        np.float64,
    )
    cont = np.nan_to_num(cont, nan=0.0, posinf=0.0, neginf=0.0)
    mu, sd = cont.mean(0), cont.std(0)
    cont = (cont - mu) / np.where(sd > 0, sd, 1.0)
    ty = np.zeros((n, len(SEG_TYPES)))
    ct = np.zeros((n, len(CH_TYPES)))
    for i, r in enumerate(raw):
        ty[
            i, SEG_TYPES.index(r["error_type"]) if r["error_type"] in SEG_TYPES else len(SEG_TYPES) - 1
        ] = 1.0
        ct[i, CH_TYPES.index(r["channel_type"]) if r["channel_type"] in CH_TYPES else 0] = 1.0
    # column order follows the spec's feature order: length, correction, type, sync, chronos, channel type, group, disagreement
    F = np.hstack([cont[:, 0:2], ty, cont[:, 2:4], ct, cont[:, 4:6]])
    return F, raw


# ---------------------------------------------------------------------------------------------------------- k-means
def _kpp(F, k, rng):
    n = F.shape[0]
    idx = [int(rng.integers(n))]
    d2 = np.sum((F - F[idx[0]]) ** 2, 1)
    for _ in range(1, k):
        tot = d2.sum()
        if tot <= 0:
            rest = np.setdiff1d(np.arange(n), idx)
            j = int(rest[rng.integers(rest.size)])
        else:
            j = int(rng.choice(n, p=d2 / tot))
        idx.append(j)
        d2 = np.minimum(d2, np.sum((F - F[j]) ** 2, 1))
    return F[idx].copy()


def _lloyd(F, cen, max_iter=300):
    lab = None
    for _ in range(max_iter):
        D = ((F[:, None, :] - cen[None, :, :]) ** 2).sum(-1)
        new = np.argmin(D, 1)
        for j in range(cen.shape[0]):  # empty cluster -> the point farthest from its centre
            if not np.any(new == j):
                far = int(np.argmax(D[np.arange(len(F)), new]))
                new[far] = j
                D[far] = np.inf
                D[far, j] = 0.0
        if lab is not None and np.array_equal(new, lab):
            break
        lab = new
        cen = np.stack([F[lab == j].mean(0) for j in range(cen.shape[0])])
    inert = float(np.sum((F - cen[lab]) ** 2))
    return lab, cen, inert


def kmeans(F, k, seed, n_init=10, max_iter=300):
    """deterministic k-means: k-means++ init from np.random.default_rng(seed), n_init restarts, best inertia (first on
    ties). Returns (labels (n,), centres (k, F))."""
    F = np.asarray(F, np.float64)
    n = F.shape[0]
    k = int(min(k, len(np.unique(F, axis=0)))) if n else 0
    if k == 0:
        return np.zeros(0, np.int64), np.zeros((0, F.shape[1] if F.ndim == 2 else 0))
    rng = np.random.default_rng(int(seed))
    best = None
    for _ in range(int(n_init)):
        lab, cen, inert = _lloyd(F, _kpp(F, k, rng), max_iter)
        if best is None or inert < best[2] - 1e-12:
            best = (lab, cen, inert)
    return best[0].astype(np.int64), best[1]


def representatives(F, labels, centres):
    reps = []
    for j in range(centres.shape[0]):
        m = np.flatnonzero(labels == j)
        d = np.sum((F[m] - centres[j]) ** 2, 1)
        reps.append(int(m[int(np.argmin(d))]))
    return reps


def propagation(F, labels, reps):
    """inherit (n,): index of the representative whose decision candidate i takes (-1: none). Member m of cluster j
    inherits iff ||F_m - F_rep|| <= median pairwise distance among the members of cluster j."""
    n = F.shape[0]
    inh = np.full(n, -1, np.int64)
    for j, r in enumerate(reps):
        m = np.flatnonzero(labels == j)
        inh[r] = r
        if m.size < 2:
            continue
        P = np.sqrt(((F[m][:, None, :] - F[m][None, :, :]) ** 2).sum(-1))
        med = float(np.median(P[np.triu_indices(m.size, 1)]))
        dr = np.sqrt(((F[m] - F[r]) ** 2).sum(1))
        inh[m[dr <= med + 1e-12]] = r
    return inh


# ---------------------------------------------------------------------------------------------- answers, decisions
def map_answer(ans, version1):
    """VLM answer of one image -> 'keep' / 'corrected' / 'undecidable'. version1 = content of Version 1 (left column)."""
    if ans is None or ans.get("choice") not in ("1", "2") or ans.get("confidence") == "low":
        return "undecidable"
    other = "corrected" if version1 == "observed" else "observed"
    v = version1 if ans["choice"] == "1" else other
    return "keep" if v == "observed" else "corrected"


def consistent(a, b):
    return a if (a == b and a != "undecidable") else "undecidable"


def prob_corrected(ans, version1):

    if ans is None:
        return None
    p = ans.get("probs")
    if not p:
        ch = ans.get("choice") if ans.get("parsed", True) else "undecidable"
        p = {c: float(c == ch) for c in ("1", "2", "undecidable")}
    pc = p.get("1", 0.0) if version1 == "corrected" else p.get("2", 0.0)
    return float(pc + 0.5 * p.get("undecidable", 0.0))


def q_discrete(ans, version1):

    if ans is None:
        return None
    d = map_answer(ans, version1)
    return 1.0 if d == "corrected" else (0.0 if d == "keep" else 0.5)


def prob_decision(qa, qb, hi=Q_HI, lo=Q_LO):

    v = [x for x in (qa, qb) if x is not None]
    if not v:
        return "undecidable", None
    q = float(np.mean(v))
    return ("corrected" if q >= hi else ("keep" if q <= lo else "undecidable")), q


def plan_calls(n_reps, per_call, rng):
    """image 2i = layout A of representative i, 2i+1 = layout B. Calls: layout-A images in representative order, then the
    layout-B images in a seeded permutation, chunks of per_call (the two images of a segment never share a call).
    """
    a = [2 * i for i in range(n_reps)]
    b = [2 * int(i) + 1 for i in rng.permutation(n_reps)] if n_reps else []
    ch = lambda v: [v[i : i + per_call] for i in range(0, len(v), per_call)]
    return ch(a) + ch(b)


# --------------------------------------------------------------------------------------------------------- effects
def apply_pi(pi, obs, judged):
    """A7 step 3: 'corrected' -> min(pi, 0.1), 'keep' -> max(pi, 0.9) on observed cells of the judged segments; a cell
    under both decisions is left unchanged. Returns (pi', info)."""
    T, C = pi.shape
    mc, mk = np.zeros((T, C), bool), np.zeros((T, C), bool)
    for j in judged:
        if j["decision"] == "corrected":
            mc[j["s"] : j["e"], j["c"]] = True
        elif j["decision"] == "keep":
            mk[j["s"] : j["e"], j["c"]] = True
    both = mc & mk
    mc, mk = mc & ~both & obs, mk & ~both & obs
    out = np.where(mc, np.minimum(pi, PI_CORRECTED), pi)
    out = np.where(mk, np.maximum(out, PI_KEEP), out)
    return out, dict(
        cells_corrected=int(mc.sum()),
        cells_keep=int(mk.sum()),
        cells_conflict=int((both & obs).sum()),
        pi_changed=int(np.sum(out != pi)),
    )


def make_odds_fn(judged, overlap=OVERLAP):
    """round-2 posterior-odds multipliers: callable(list of Seg2) -> (n,) array (see module docstring, step 6)."""
    by_c = {}
    for j in judged:
        if j["decision"] in ("corrected", "keep"):
            by_c.setdefault(int(j["c"]), []).append(j)
    log = []

    def odds_fn(segs):
        m = np.ones(len(segs))
        for i, sg in enumerate(segs):
            up = down = False
            Ls = int(sg.e) - int(sg.s)
            for j in by_c.get(int(sg.c), ()):
                ov = min(int(sg.e), j["e"]) - max(int(sg.s), j["s"])
                if ov <= 0 or ov < overlap * min(Ls, j["e"] - j["s"]):
                    continue
                if j["decision"] == "keep":
                    down = True
                elif j["type"] == "disagree" or j["type"] == sg.type:
                    up = True
            if up and not down:
                m[i] = ODDS_CORRECTED
            elif down and not up:
                m[i] = ODDS_KEEP
        log.append(
            dict(n=len(segs), x2=int(np.sum(m == ODDS_CORRECTED)), x05=int(np.sum(m == ODDS_KEEP)))
        )
        return m

    odds_fn.log = log
    return odds_fn


# --------------------------------------------------------------------------------------------------------- driver
def _client_from(params, art):
    from .vlm_client import VLMClient, MAX_TOKENS, IMAGES_PER_CALL

    return VLMClient(
        backend=params.get("vlm_backend", "queue"),
        workdir=(os.path.join(art, "a6") if art else None),
        cache_dir=params.get("vlm_cache"),
        max_tokens=int(params.get("vlm_max_tokens", MAX_TOKENS)),
        images_per_call=int(params.get("vlm_images_per_call", IMAGES_PER_CALL)),
        model_id=params.get("vlm_model_id"),
        timeout=params.get("vlm_timeout"),
        prob=bool(params.get("a6_prob")),
    )


def run_a6(ctx, r1, rec, gA, gB, g_cross, ch, scales, rid, params=None, art=None, client=None):
    """A6 end to end. Returns (judged, info): judged = list of dict(c, s, e, type, kind, decision in {corrected, keep},
    rep, propagated) for every reviewed candidate that received an adopted decision (representatives and inheritors).
    """
    from . import render

    params = params or {}
    _, rng = seeds.reset(rid, "part_a.attrib", 0)
    sigma, phi = scales["sigma"], scales["phi"]
    k1 = kind1_candidates(ctx, r1, rec, float(params.get("a6_p_min", P_MIN)))
    k2 = kind2_candidates(
        ctx,
        gA,
        gB,
        g_cross,
        sigma,
        float(params.get("a6_dis_k", DIS_K)),
        int(params.get("a6_dis_min_len", DIS_MIN_LEN)),
    )
    rev = rank(k1 + k2, int(params.get("a6_n_review", N_REVIEW)))
    info = dict(
        n_kind1=len(k1),
        n_kind2=len(k2),
        n_kind1_peeled=int(sum(c["peeled"] for c in k1)),
        n_review=len(rev),
        recorder=dict(
            rounds=len(rec.rounds) if rec else 0,
            peeled=len(rec.peeled) if rec else 0,
            final_ctx=bool(rec is not None and rec.final_ctx is not None),
        ),
    )
    if not rev:
        info.update(n_clusters=0, n_reps=0, adopted={}, judged={})
        return [], info
    F, raw = features(ctx, rev, gA, gB, g_cross, sigma, phi, None if ch is None else ch.get("dev"))
    kseed = seeds.seed_of(rid, "part_a.attrib.kmeans", 0)
    labels, cen = kmeans(F, int(params.get("a6_n_clusters", N_CLUSTERS)), kseed)
    reps = representatives(F, labels, cen)
    lefts = ["observed" if b == 0 else "corrected" for b in rng.integers(0, 2, size=len(reps))]
    images, hints = [], []
    q05 = None if ch is None else ch.get("q05")
    q95 = None if ch is None else ch.get("q95")
    imgdir = os.path.join(art, "a6", "img") if art else None
    if imgdir:
        os.makedirs(imgdir, exist_ok=True)
    for i, r in enumerate(reps):
        cd = rev[r]
        c = cd["c"]
        band = None if q05 is None else (q05[:, c], q95[:, c])
        prt = [
            (np.where(ctx.obs[:, k], ctx.X[:, k], np.nan), float(np.nan_to_num(ctx.R[c, k])))
            for k in (ctx.partners[c] if ctx.partners is not None else [])
            if k >= 0
        ]
        for lay in ("A", "B"):
            png = render.render(
                ctx.X, ctx.obs, c, cd["s"], cd["e"], cd["xhat"], lefts[i], lay, band, prt
            )
            images.append(png)
            hints.append(dict(left=render.version_left(lay, lefts[i])))
            if imgdir:
                with open(os.path.join(imgdir, f"rep{i:02d}_{lay}.png"), "wb") as f:
                    f.write(png)
    from .vlm_client import IMAGES_PER_CALL

    calls = plan_calls(len(reps), int(params.get("vlm_images_per_call", IMAGES_PER_CALL)), rng)
    client = client or _client_from(params, art)
    answers, vinfo = client.ask(images, calls, hints)
    rep_dec, rep_rows = {}, []
    use_prob = bool(params.get("a6_prob"))
    theta = params.get("a6_confirm_theta")
    for i, r in enumerate(reps):
        da = map_answer(answers[2 * i], render.version_left("A", lefts[i]))
        db = map_answer(answers[2 * i + 1], render.version_left("B", lefts[i]))
        row = dict(
            rep=i,
            cand=int(r),
            cluster=int(labels[r]),
            left_A=lefts[i],
            A=answers[2 * i],
            B=answers[2 * i + 1],
            mapped_A=da,
            mapped_B=db,
        )
        if theta is not None:
            fq = (
                prob_corrected if use_prob else q_discrete
            )  # discrete answers), 'corrected' iff q >= theta, no 'keep'
            qa = fq(answers[2 * i], render.version_left("A", lefts[i]))
            qb = fq(answers[2 * i + 1], render.version_left("B", lefts[i]))
            v = [x for x in (qa, qb) if x is not None]
            q = float(np.mean(v)) if v else None
            rep_dec[r] = "corrected" if (q is not None and q >= float(theta) - 1e-12) else "undecidable"
            row.update(q_A=qa, q_B=qb, q=q)
        elif use_prob:
            qa = prob_corrected(answers[2 * i], render.version_left("A", lefts[i]))
            qb = prob_corrected(answers[2 * i + 1], render.version_left("B", lefts[i]))
            rep_dec[r], q = prob_decision(
                qa, qb, float(params.get("a6_q_hi", Q_HI)), float(params.get("a6_q_lo", Q_LO))
            )
            row.update(q_A=qa, q_B=qb, q=q)
        else:
            rep_dec[r] = consistent(da, db)
        row["decision"] = rep_dec[r]
        rep_rows.append(row)
    inh = propagation(F, labels, reps)
    judged = []
    for i, cd in enumerate(rev):
        r = int(inh[i])
        if r < 0 or rep_dec.get(r, "undecidable") == "undecidable":
            continue
        judged.append(
            dict(
                c=cd["c"],
                s=cd["s"],
                e=cd["e"],
                type=cd["type"],
                kind=cd["kind"],
                decision=rep_dec[r],
                rep=r,
                propagated=bool(r != i),
            )
        )
    agree = [row["mapped_A"] == row["mapped_B"] for row in rep_rows]
    adopted = [row["decision"] for row in rep_rows if row["decision"] != "undecidable"]
    if use_prob:
        pl = [
            a["probs"]["1"] / max(a["probs"]["1"] + a["probs"]["2"], 1e-12)
            for a in answers
            if a and a.get("probs")
        ]
        qs = [row["q"] for row in rep_rows if row.get("q") is not None]
        info.update(
            a6_prob=True,
            q_thresholds=[float(params.get("a6_q_lo", Q_LO)), float(params.get("a6_q_hi", Q_HI))],
            mean_p_left=float(np.mean(pl)) if pl else None,
            n_with_probs=len(pl),
            mean_q=float(np.mean(qs)) if qs else None,
        )
    if theta is not None:
        info.update(
            a6_confirm_theta=float(theta),
            q_hist={
                str(x): int(sum(1 for row in rep_rows if row.get("q") == x))
                for x in (0.0, 0.25, 0.5, 0.75, 1.0)
            },
        )
    info.update(
        n_clusters=int(cen.shape[0]),
        n_reps=len(reps),
        kmeans_seed=int(kseed),
        features=list(FEATURES),
        layout_agreement=float(np.mean(agree)) if agree else None,
        adopted={d: adopted.count(d) for d in ("corrected", "keep")},
        judged={d: int(sum(j["decision"] == d for j in judged)) for d in ("corrected", "keep")},
        n_propagated=int(sum(j["propagated"] for j in judged)),
        vlm=vinfo,
    )
    if art:
        d = os.path.join(art, "a6")
        os.makedirs(d, exist_ok=True)
        json.dump(
            [
                dict(
                    {k: v for k, v in cd.items() if k != "xhat"},
                    cluster=int(labels[i]),
                    inherit=int(inh[i]),
                    features=raw[i],
                )
                for i, cd in enumerate(rev)
            ],
            open(os.path.join(d, "candidates.json"), "w"),
            default=_js,
        )
        json.dump(
            dict(reps=rep_rows, judged=judged, info=info),
            open(os.path.join(d, "decisions.json"), "w"),
            default=_js,
            indent=1,
        )
    return judged, info


def _js(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return str(o)
