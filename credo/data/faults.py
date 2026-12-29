"""Track B fault placement, scale estimation and contextual validity rules."""

import numpy as np
import json
from numpy.lib.stride_tricks import sliding_window_view
from .settings import P, as_np_band

MAIN, HELDOUT = P("families_main"), P("families_heldout")
CODE = {f: i for i, f in enumerate(MAIN + HELDOUT)}
TIER_CODE = {"E": 0, "M": 1, "H": 2}
TIERS = {f: ("MH" if f in ("CTX", "LAG") else "EMH") for f in MAIN + HELDOUT}


def scenarios():
    out = {}
    for k, (rho, fams) in P("scenarios").items():
        if k == "single_r10":
            out.update({f"single_{f}_r10": (rho, [f]) for f in MAIN})
        else:
            out[k] = (rho, MAIN if fams == "main" else [fams])
    return out


SCEN = scenarios()
SCEN_CODE = {s: i for i, s in enumerate(sorted(SCEN))}


def window(x, w):
    a, b = (w - 1) // 2, w // 2
    return sliding_window_view(np.pad(x, (a, b), mode="edge"), w)


def local_mad(r, w):
    W = window(r, w)
    med = np.median(W, axis=1, keepdims=True)
    return 1.4826 * np.median(np.abs(W - med), axis=1)


def gcv_ridge(A, y, grid):
    """ridge coefficient with alpha chosen by generalised cross-validation (Golub, Heath, Wahba 1979):
    GCV(alpha) = n RSS / (n - tr H)^2, H = A (A'A + alpha I)^-1 A'"""
    U, sv, Vt = np.linalg.svd(A, full_matrices=False)
    uy = U.T @ y
    n = len(y)
    best = None
    for al in grid:
        d = sv**2 / (sv**2 + al)
        rss = float(np.sum((y - U @ (d * uy)) ** 2))
        g = n * rss / (n - d.sum()) ** 2
        if best is None or g < best[0]:
            best = (g, al, Vt.T @ (sv / (sv**2 + al) * uy))
    return best[2], best[1]


def compute_scales(X, Pd, const, alphas_out=None):
    T, F = X.shape
    s_c = 1.4826 * np.median(np.abs(X - np.median(X, 0)), 0)
    s_loc_raw = np.zeros_like(X)
    s_loc = np.zeros_like(X)
    s_ctx = np.zeros_like(X)
    valid = [c for c in range(F) if c not in const]
    Zs = (X[:, valid] - X[:, valid].mean(0)) / X[:, valid].std(0)
    wl, wm, fl = P("sigma_loc_window"), P("sigma_loc_median"), P("sigma_loc_floor")
    for j, c in enumerate(valid):
        r = X[:, c] - np.median(window(X[:, c], wm), axis=1)
        v = local_mad(r, wl)
        s_loc_raw[:, c] = v
        s_loc[:, c] = np.where(v > 0, v, fl * s_c[c])
        others = [k for k in range(len(valid)) if k != j]
        if others:
            A = Zs[:, others]
            beta, al = gcv_ridge(A, Zs[:, j], P("ctx_ridge_alpha_grid"))
            if alphas_out is not None:
                alphas_out[int(c)] = al
            ctx = local_mad((Zs[:, j] - A @ beta) * X[:, c].std(), wl)
        else:
            ctx = np.full(T, np.inf)
        if Pd:
            r2 = np.r_[np.full(Pd, np.nan), X[Pd:, c] - X[:-Pd, c]]
            r2[:Pd] = r2[Pd : 2 * Pd]
            ctx = np.minimum(ctx, local_mad(r2, wl))
        s_ctx[:, c] = np.maximum(ctx, P("ctx_floor") * s_c[c])
    return s_c, s_loc_raw, s_loc, s_ctx


class Injector:
    def __init__(self, X, meta, scales, anomaly, scenario, seed):
        self.X, self.meta = X, meta
        self.T, self.F = X.shape
        self.const = set(meta["constant_channels"])
        self.valid = [c for c in range(self.F) if c not in self.const]
        self.s_c, s_loc_raw, self.s_loc, self.s_ctx = scales
        self.flat = np.zeros_like(X, bool)
        w = P("flat_window")
        for c in self.valid:
            rng_w = window(X[:, c], w)
            self.flat[:, c] = (s_loc_raw[:, c] == 0) & (
                (rng_w.max(1) - rng_w.min(1)) < P("flat_threshold") * self.s_c[c]
            )
        self.med = np.median(X, 0)
        self.P = meta["period"]
        self.ctx_gap = 2 * self.P if self.P else P("ctx_source_gap_noperiod")
        self.rho, self.fams = SCEN[scenario]
        ss = np.random.SeedSequence([P("config_seed"), meta["id"], SCEN_CODE[scenario], seed])
        kids = ss.spawn(self.F + 1)
        self.rng_ev = np.random.default_rng(kids[0])
        self.rng_ch = [np.random.default_rng(k) for k in kids[1:]]
        self.occ = np.zeros((self.T, self.F), bool)
        self.blocked = np.zeros(self.T, bool)
        self.blocked[: P("start_min")] = True
        self.blocked |= anomaly
        seg = np.zeros(self.T, np.int64)
        if meta.get("splits"):
            for i, (a, b) in enumerate(meta["splits"].values()):
                seg[a:b] = i
        self.seg = seg
        self.dirty = X.copy()
        self.fam = np.full((self.T, self.F), -1, np.int8)
        self.tier = np.full((self.T, self.F), -1, np.int8)
        self.eid = np.full((self.T, self.F), -1, np.int32)
        self.events = []
        self.n_event = 0
        self.stats = dict(
            demoted=0,
            hard_redraws=0,
            band_redraws=0,
            flat_redraws=0,
            gain_redraws=0,
            invalid_redraws=0,
            invalid_discarded=0,
            gain_discarded=0,
            place_failures=0,
            ctx_cap_hits=0,
            stk_cap_hits=0,
            demoted_redraw_failed=0,
        )
        self.ft = {}
        self.cur = None

    def free(self, s, L, chans):
        if (
            s < 0
            or s + L > self.T
            or self.blocked[s : s + L].any()
            or self.seg[s] != self.seg[s + L - 1]
        ):
            return False
        a, b = max(0, s - P("gap")), min(self.T, s + L + P("gap"))
        return not self.occ[a:b, chans].any()

    def draw_start(self, L, chans, tries=400):
        rng = self.rng_ch[chans[0]]
        lo, hi = P("start_min"), self.T - L
        if hi < lo:
            return None
        for _ in range(tries):
            s = int(rng.integers(lo, hi + 1))
            if self.free(s, L, chans):
                return s
        return None

    def part(self, fam, tier, s, L, c, kind):
        x = self.X[:, c]
        rng = self.rng_ch[c]
        seg = x[s : s + L]
        if fam == "MIS":
            return np.full(L, np.nan), {}
        if fam == "SPK":
            k = rng.uniform(*P("SPK")["k"][tier]) * rng.choice([-1, 1])
            return seg + k * self.s_loc[s : s + L, c], {"k": float(k)}
        if fam == "NSE":
            r = rng.uniform(*P("NSE")["r"][tier])
            return seg + rng.normal(0, 1, L) * r * self.s_loc[s : s + L, c], {"r": float(r)}
        if fam == "STK":
            return np.full(L, x[s - 1]), {"value": float(x[s - 1])}
        if fam == "OFS" and kind == "add":
            b = rng.uniform(*P("OFS")["b"][tier]) * rng.choice([-1, 1])
            return seg + b * self.s_c[c], {"kind": "add", "b": float(b)}
        if fam == "OFS" and kind == "gain":
            lo, hi = np.log(P("OFS")["gain_range_log_uniform"][0]), np.log(
                P("OFS")["gain_range_log_uniform"][1]
            )
            band = as_np_band(P("OFS")["gain_band_dev_over_sigma_c"][tier])
            for _ in range(P("OFS")["gain_redraws"] + 1):
                g = float(np.exp(rng.uniform(lo, hi)))
                new = self.med[c] + g * (seg - self.med[c])
                dev = float(np.mean(np.abs(new - seg)) / self.s_c[c])
                if band[0] <= dev < band[1] or (tier == "E" and dev == band[1]):
                    return new, {"kind": "gain", "g": g, "dev_over_sigma_c": dev}
                self.bump("gain_redraws")
            self.bump("gain_discarded")
            return None, {}
        if fam == "DRF":
            A = rng.uniform(*P("DRF")["A"][tier]) * rng.choice([-1, 1])
            ramp = np.linspace(0.0, 1.0, L)
            return seg + A * self.s_c[c] * ramp, {"A": float(A)}
        if fam == "CTX":
            for _ in range(P("ctx_source_tries")):
                u = int(rng.integers(0, self.T - L + 1))
                if abs(u - s) < self.ctx_gap:
                    continue
                src = x[u : u + L]
                new = src + np.linspace(seg[0] - src[0], seg[-1] - src[-1], L)
                lvl = abs(np.mean(new - seg)) / self.s_c[c]
                if (tier == "M" and lvl >= P("CTX")["level_M_min"]) or (
                    tier == "H" and lvl < P("CTX")["level_H_max"]
                ):
                    return new, {"source": u, "level_diff": float(lvl)}
            self.bump("ctx_cap_hits")
            return None, {}
        if fam == "LAG":
            d = int(rng.integers(P("LAG")["d"][tier][0], P("LAG")["d"][tier][1] + 1))
            return x[s - d : s + L - d].copy(), {"d": d}
        raise ValueError(fam)

    def bump(self, key, n=1):
        self.stats[key] += n
        d = self.ft.setdefault(self.cur, {})
        d[key] = d.get(key, 0) + n

    def place(self, fam, tier, budget_left, demoted=False):
        self.cur = f"{fam}/{tier}"
        rng = self.rng_ev
        Lr = P(fam)["L"][tier]
        V = self.valid
        allch = fam == "MIS" and rng.random() < P("mis_allchannel_share")
        if allch and budget_left < Lr[0] * len(V):
            allch = False
        if allch:
            chans = list(V)
        else:
            ks = P("multichannel_k")
            k = (
                min(int(rng.integers(ks[0], ks[1] + 1)), len(V))
                if rng.random() < P("multichannel_share")
                else 1
            )
            chans = sorted(rng.choice(V, size=k, replace=False).tolist())
        kind = ("gain" if rng.random() < P("OFS")["gain_share"] else "add") if fam == "OFS" else None
        Lmax = Lr[1]
        if budget_left < Lr[1] * len(chans):
            if budget_left >= Lr[0] * len(chans):
                Lmax = max(Lr[0], budget_left // len(chans))
            elif not allch and budget_left >= Lr[0]:
                chans = chans[:1]
                Lmax = max(Lr[0], min(Lr[1], budget_left))
        hard = tier == "H" and fam != "MIS"
        band = as_np_band(P("STK")["band_dev_over_sigma_loc"][tier]) if fam == "STK" else None
        tries = P("STK")["band_tries"] if band is not None else (P("hard_redraws") + 1 if hard else 1)
        tries = max(tries, P("invalid_redraws") + 1) if fam != "MIS" else tries
        hard_left = P("hard_redraws") + 1 if hard else 0
        invalid_left = P("invalid_redraws") + 1 if fam != "MIS" else 0
        tau = P("tau")
        last = None
        for attempt in range(tries):
            L = int(self.rng_ch[chans[0]].integers(Lr[0], Lmax + 1))
            s = self.draw_start(L, chans)
            if s is None:
                continue
            if hard and self.flat[s : s + L, chans].any():
                self.bump("flat_redraws")
                continue
            parts, ok = [], True
            for c in chans:
                v, prm = self.part(fam, tier, s, L, c, kind)
                if v is None:
                    ok = False
                    break
                parts.append((c, v, prm))
            if not ok:
                continue
            if fam != "MIS":
                devn = np.concatenate(
                    [np.abs(v - self.X[s : s + L, c]) / self.s_c[c] for c, v, _ in parts]
                )
                if devn.mean() < tau:
                    invalid_left -= 1
                    self.bump("invalid_redraws")
                    if invalid_left <= 0:
                        self.bump("invalid_discarded")
                        return 0
                    continue
                dev = np.concatenate([np.abs(v - self.X[s : s + L, c]) for c, v, _ in parts])
                loc = np.concatenate([self.s_loc[s : s + L, c] for c, _, _ in parts])
                r_loc = float(dev.mean() / loc.mean())

                s_ctx = [
                    float(np.linalg.norm(v - self.X[s : s + L, c]) / self.s_ctx[s : s + L, c].mean())
                    for c, v, _ in parts
                ]
                r_ctx = float(min(s_ctx))
            else:
                r_ctx = r_loc = float("nan")
            if band is not None and not (band[0] <= r_loc < band[1]):
                self.bump("band_redraws")
                continue
            last = (s, L, parts, r_ctx, r_loc)
            if hard_left and r_ctx < P("hard_ratio_ctx"):
                hard_left -= 1
                if hard_left > 0:
                    self.bump("hard_redraws")
                    continue
                break
            return self.commit(fam, tier, s, L, parts, r_ctx, r_loc, demoted=demoted)
        if band is not None and last is None:
            self.bump("stk_cap_hits")
        if last is not None and hard:
            self.bump("demoted")

            n = self.place(fam, "M", budget_left, demoted=True)
            self.cur = f"{fam}/{tier}"
            if n == 0:
                self.bump("demoted_redraw_failed")
            return n
        self.bump("place_failures")
        return 0

    def commit(self, fam, tier, s, L, parts, r_ctx, r_loc, demoted):
        eid = self.n_event
        self.n_event += 1
        for c, v, prm in parts:
            self.dirty[s : s + L, c] = v
            self.fam[s : s + L, c] = CODE[fam]
            self.tier[s : s + L, c] = TIER_CODE[tier]
            self.eid[s : s + L, c] = eid
            self.occ[s : s + L, c] = True
            row = dict(
                event_id=eid,
                family=fam,
                tier=tier,
                channel=c,
                start=s,
                length=L,
                n_channels=len(parts),
                params=json.dumps(prm),
                demoted=demoted,
                event_min_S_ctx=r_ctx,
                event_dev_over_sloc=r_loc,
            )
            if fam != "MIS":
                dv = np.abs(v - self.X[s : s + L, c])
                row.update(
                    S_ctx=float(
                        np.linalg.norm(v - self.X[s : s + L, c]) / self.s_ctx[s : s + L, c].mean()
                    ),
                    dev_over_sloc=float(dv.mean() / self.s_loc[s : s + L, c].mean()),
                    dev_over_sctx=float(dv.mean() / self.s_ctx[s : s + L, c].mean()),
                    dev_over_sc=float(dv.mean() / self.s_c[c]),
                )
            self.events.append(row)
        return L * len(parts)

    def run(self):
        total = int(round(self.rho * self.T * len(self.valid)))
        per_fam = total / len(self.fams)
        order = sorted(self.fams, key=lambda f: -np.mean(P(f)["L"][TIERS[f][-1]]))
        budgets = {(f, t): per_fam / len(TIERS[f]) for f in order for t in TIERS[f]}
        placed = {k: 0 for k in budgets}
        for f in order:
            stall = 0
            while True:
                left = {t: budgets[(f, t)] - placed[(f, t)] for t in TIERS[f]}
                open_t = [t for t in TIERS[f] if left[t] >= P(f)["L"][t][0]]
                if not open_t or stall > 200:
                    break
                t = open_t[int(self.rng_ev.integers(len(open_t)))]
                n = self.place(f, t, int(left[t]))
                if n == 0:
                    stall += 1
                else:
                    placed[(f, t)] += n
                    stall = 0
        return self
