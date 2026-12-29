import numpy as np

from .fusion import CELL, ONE, seg_arrays, seg_median

PB_TYPES = (
    "spike",
    "stuck",
    "struct",
)
DEF = dict(
    min_judges=3,
    judge_lfdr=0.05,
    p_min=0.95,
    max_len=64,
    fmr=True,
    types=None,
    rows=False,
    spike_min=0,
    spike_gap=-1,
    spike_rate=0.0,
)


def parse(refine):
    """refine parameter -> config dict or None (off)"""
    if not refine:
        return None
    r = {} if refine is True else dict(refine)
    bad = sorted(set(r) - set(DEF))
    assert not bad, f"refine: unknown key(s) {bad}"
    c = dict(DEF, **r)
    return dict(
        min_judges=int(c["min_judges"]),
        judge_lfdr=float(c["judge_lfdr"]),
        p_min=float(c["p_min"]),
        max_len=int(c["max_len"]),
        fmr=bool(c["fmr"]),
        types=(None if c["types"] is None else sorted(str(t) for t in c["types"])),
        rows=bool(c["rows"]),
        spike_min=int(c["spike_min"]),
        spike_gap=int(c["spike_gap"]),
        spike_rate=float(c["spike_rate"]),
    )


class Refine:
    """judge evidence of one cell (all judges, whatever the fusion weights) + the refine filter"""

    def __init__(self, cfg, path, T, C):
        self.cfg, self.T, self.C = cfg, int(T), int(C)
        self.lf, self.row = {}, None
        if path:
            try:
                with np.load(path, allow_pickle=False) as z:
                    for j in CELL:
                        k = f"lfdr_{j}"
                        if k in z.files and z[k].shape == (self.T, self.C):
                            a = np.asarray(z[k], np.float32)
                            self.lf[j] = np.where(a >= ONE, np.float32(np.nan), a)
                    if "row_lfdr" in z.files and z["row_lfdr"].shape == (self.T,):
                        a = np.asarray(z["row_lfdr"], np.float32)
                        self.row = np.where(a >= ONE, np.float32(np.nan), a)
            except (OSError, ValueError):
                pass
        self.info = dict(
            cfg,
            path_found=bool(self.lf or self.row is not None),
            judges=sorted(self.lf) + (["J4"] if self.row is not None else []),
            rounds=[],
            rows_kept=None,
        )

    def votes(self, segs, lf1):
        """(n,) number of judges with lfdr < judge_lfdr over each segment, and {judge: (n,) bool}"""
        thr = self.cfg["judge_lfdr"]
        c, s, e = seg_arrays(segs)
        l1 = np.asarray(lf1, np.float64)
        per = {"J1": np.isfinite(l1) & (l1 < thr)}
        for j, a in self.lf.items():
            med = seg_median(a, c, s, e)
            per[j] = np.isfinite(med) & (med < thr)
        if self.row is not None:
            med = seg_median(self.row, np.zeros(c.size, np.int64), s, e)
            per["J4"] = np.isfinite(med) & (med < thr)
        n = np.zeros(len(segs), np.int64)
        for v in per.values():
            n += v
        return n, per

    def ok(self, segs, lf1, p, acc=None, obs=None):
        """(n,) bool: the three conditions (and the FMR acceptance acc when fmr) -> refined segments"""
        n_seg = len(segs)
        if n_seg == 0:
            self.info["rounds"].append(dict(n=0))
            return np.zeros(0, bool)
        cf = self.cfg
        n, per = self.votes(segs, lf1)
        _, s, e = seg_arrays(segs)
        p = np.asarray(p, np.float64)
        okj, okp, okl = (
            n >= cf["min_judges"],
            np.isfinite(p) & (p > cf["p_min"]),
            (e - s) <= cf["max_len"],
        )
        okt = (
            np.ones(n_seg, bool)
            if cf["types"] is None
            else np.array([sg.type in cf["types"] for sg in segs])
        )
        out = okj & okp & okl & okt
        if cf["fmr"] and acc is not None:
            out &= np.asarray(acc, bool)
        n_sp_drop = 0
        if (
            cf["spike_min"] > 1 or cf["spike_rate"] > 0
        ):  # sporadic spikes: a channel needs >= spike_min refined spike events
            ch = np.asarray([int(sg.c) for sg in segs], np.int64)
            sp = out & np.array([sg.type == "spike" for sg in segs])
            cnt = np.zeros(self.C, np.int64)
            last = {}
            for i in sorted(np.flatnonzero(sp).tolist(), key=lambda i: (ch[i], int(segs[i].s))):
                c_, s_, e_ = int(ch[i]), int(segs[i].s), int(segs[i].e)
                if cf["spike_gap"] < 0 or c_ not in last or s_ - last[c_] > cf["spike_gap"]:
                    cnt[
                        c_
                    ] += 1  # a new event (spike_gap >= 0: spikes <= spike_gap apart form one event)
                last[c_] = max(last.get(c_, e_), e_)
            need = np.full(self.C, float(cf["spike_min"]))
            if (
                cf["spike_rate"] > 0 and obs is not None
            ):  # ... and >= spike_rate events per 10^4 observed cells of the channel
                need = np.maximum(need, cf["spike_rate"] * np.asarray(obs, bool).sum(0) / 1e4)
            drop = sp & (cnt[ch] < need[ch])
            out &= ~drop
            n_sp_drop = int(drop.sum())
        by = {}
        for sg, a in zip(segs, out):
            if a:
                by[sg.type] = by.get(sg.type, 0) + 1
        self.info["rounds"].append(
            dict(
                n=n_seg,
                judges=int(okj.sum()),
                p=int(okp.sum()),
                length=int(okl.sum()),
                judges_p=int((okj & okp).sum()),
                accepted_base=(None if acc is None else int(np.sum(acc))),
                refined=int(out.sum()),
                cells=int(np.sum((e - s)[out])),
                by_type=by,
                spike_min_dropped=n_sp_drop,
                votes={j: int(v.sum()) for j, v in per.items()},
            )
        )
        return out

    def rows_ok(self, rs, re_, rlf):
        """(k,) bool: J4 row segments kept (rows option; default none)"""
        rs, re_, rlf = np.asarray(rs), np.asarray(re_), np.asarray(rlf, np.float64)
        out = np.zeros(rs.size, bool)
        if self.cfg["rows"]:
            out = (
                np.isfinite(rlf) & (1.0 - rlf > self.cfg["p_min"]) & ((re_ - rs) <= self.cfg["max_len"])
            )
        self.info["rows_kept"] = dict(n=int(rs.size), kept=int(out.sum()))
        return out

    def fill(self, fill_fn, xw, hid, obs, segs, acc, rws, sn):
        """(g_fill, g_fill_val) with a pullback selector as fill_fn: refined observed cells take the selected pullback, the
        rest (missing cells) the plain completion of the same hidden set; no refined cell -> plain completion only (no
        selection), identical to the q1 path"""
        w = np.zeros(hid.shape, bool)
        for sg, a in zip(segs, acc):
            if a and sg.type in PB_TYPES:
                w[int(sg.s) : int(sg.e), int(sg.c)] = True
        if rws is not None:
            for a_, b_ in zip(rws[0].tolist(), rws[1].tolist()):
                w[a_:b_, :] = True
        w &= np.asarray(obs, bool)
        self.info["written_obs_cells"] = int(w.sum())
        if w.any():
            g_sel = fill_fn(xw, hid)
            g = sn(np.where(w, g_sel, np.asarray(fill_fn.last["fill"], np.float64)))
        else:
            g = sn(fill_fn.fill_fn(xw, hid))
        return g, (lambda H: sn(fill_fn.fill_fn(xw, hid | H)))
