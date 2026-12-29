"""CREDO A6: pairwise comparison images (spec A6 step 4 and 'VLM 与 Chronos-2 的接口' -> '图的格式').

render(X, obs, c, s, e, xhat, left, layout, band, partners) -> PNG bytes, 1280 x 960, y axis in scaled units.
  close-up   two columns, Version 1 (left) and Version 2 (right), steps [s - max(L, 256), e + max(L, 256)), the segment on a
             light background, both columns overlay the same Chronos-2 q05-q95 band (only where A4 produced one)
  long       two columns, steps [s - 2048, e + 2048), segment shaded
  partners   full width, the 3 partner channels over the close-up span, each standardized over that span, labelled with their
             correlation to this channel (ctx.R: Spearman of first differences, the matrix the partners were chosen from)
  layout 'A' rows top -> bottom: close-up, long, partners; Version 1 (left column) = `left` ('observed' or 'corrected')
  layout 'B' the two columns swapped (Version 1 = the other version) and the top and middle rows exchanged
             (spec: '第二种版式把两栏互换，并把中排和上排对调').
The two versions are the dirty observation (scaled) and the same series with the segment's cells replaced by the corrected
values xhat; they differ only inside the shaded segment. Panel titles name the version by position ('Version 1' = left),
never 'observed' / 'corrected'; no dataset or channel names appear (x axis: steps relative to the segment start).

Determinism: matplotlib Figure + Agg canvas (no pyplot state), fixed DejaVu Sans, PNG metadata 'Software' removed; every
axes sits on integer pixel coordinates of equal size per kind, so a panel's plotting area is pixel-identical wherever the
layout puts it (tests/test_a6.py checks the swap / exchange at pixel level). Left/right per representative comes from the
caller's seeded generator (spec: '哪个版本放在左栏由种子决定').
"""

import io

import numpy as np

W_PX, H_PX, DPI = 1280, 960, 100
LEFT_PX, RIGHT_PX, COL_GAP_PX = 64, 16, 48
TOP_PX, ROW_H_PX, ROW_GAP_PX, BOTTOM_PX = 34, 252, 64, 44
COL_W_PX = (W_PX - LEFT_PX - RIGHT_PX - COL_GAP_PX) // 2  # 576
SHADE = "#f6d77a"
LINE = "#1f2937"
BAND = "#3b82f6"
PARTNER_COLORS = ("#d62728", "#2ca02c", "#9467bd")
LONG_PAD = 2048
CLOSE_MIN = 256


def slot_y(k):
    """bottom pixel of row slot k (0 = top)"""
    return H_PX - TOP_PX - ROW_H_PX - k * (ROW_H_PX + ROW_GAP_PX)


def col_x(j):
    return LEFT_PX + j * (COL_W_PX + COL_GAP_PX)


def plan(layout, left):
    """panel plan: list of dicts(kind in {close, long, partners}, version in {observed, corrected, None}, slot, col,
    label). layout 'A': close-up top, long middle; 'B': exchanged, and the columns swapped."""
    other = "corrected" if left == "observed" else "observed"
    v1 = left if layout == "A" else other
    v2 = other if layout == "A" else left
    rows = ("close", "long") if layout == "A" else ("long", "close")
    out = []
    for k, kind in enumerate(rows):
        for j, (ver, lab) in enumerate(((v1, "Version 1"), (v2, "Version 2"))):
            out.append(dict(kind=kind, version=ver, slot=k, col=j, label=lab))
    out.append(dict(kind="partners", version=None, slot=2, col=None, label=None))
    return out


def version_left(layout, left):
    """content of Version 1 (= left column) in this layout"""
    return plan(layout, left)[0]["version"]


def pixel_box(p):
    """(x0, y0_from_top, w, h) of a panel's axes in image pixels"""
    if p["kind"] == "partners":
        x0, w = LEFT_PX, W_PX - LEFT_PX - RIGHT_PX
    else:
        x0, w = col_x(p["col"]), COL_W_PX
    y0 = slot_y(p["slot"])
    return x0, H_PX - y0 - ROW_H_PX, w, ROW_H_PX


def _ylim(*arrs):
    v = np.concatenate([np.asarray(a, np.float64).ravel() for a in arrs if a is not None and np.size(a)])
    v = v[np.isfinite(v)]
    if v.size == 0:
        return -1.0, 1.0
    lo, hi = float(v.min()), float(v.max())
    pad = 0.08 * (hi - lo) if hi > lo else max(1.0, abs(lo)) * 0.1
    return lo - pad, hi + pad


def render(X, obs, c, s, e, xhat, left, layout, band=None, partners=()):
    """X (T,C) scaled dirty data (NaN at missing); obs (T,C); segment [s, e) of channel c; xhat (e-s,) corrected values in
    scaled units (NaN = keep the observation); left in {'observed', 'corrected'}: Version 1 of layout 'A'; band = (q05, q95)
    (T,) arrays of channel c (NaN where A4 gave none) or None; partners = list of (column (T,), r). Returns PNG bytes.
    """
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    T = X.shape[0]
    L = e - s
    x_obs = np.where(obs[:, c], X[:, c], np.nan).astype(np.float64)
    x_cor = x_obs.copy()
    xh = np.asarray(xhat, np.float64)
    seg = x_cor[s:e]
    ok = np.isfinite(xh) & np.isfinite(seg)
    seg[ok] = xh[ok]
    x_cor[s:e] = seg
    ver = dict(observed=x_obs, corrected=x_cor)
    pc = max(L, CLOSE_MIN)
    rng = dict(close=(max(0, s - pc), min(T, e + pc)), long=(max(0, s - LONG_PAD), min(T, e + LONG_PAD)))
    q05 = q95 = None
    if band is not None:
        q05, q95 = (np.asarray(b, np.float64) for b in band)
    a, b = rng["close"]
    lim = dict(
        close=_ylim(
            x_obs[a:b], x_cor[a:b], None if q05 is None else q05[a:b], None if q95 is None else q95[a:b]
        ),
        long=_ylim(x_obs[rng["long"][0] : rng["long"][1]], x_cor[rng["long"][0] : rng["long"][1]]),
    )
    fig = Figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI)
    FigureCanvasAgg(fig)
    fig.patch.set_facecolor("white")
    for p in plan(layout, left):
        x0, ytop, w, h = pixel_box(p)
        ax = fig.add_axes([x0 / W_PX, (H_PX - ytop - h) / H_PX, w / W_PX, h / H_PX])
        if p["kind"] == "partners":
            a, b = rng["close"]
            t = np.arange(a, b) - s
            ax.axvspan(-0.5, L - 0.5, color=SHADE, alpha=0.55, lw=0, zorder=0)
            for k, (col, r) in enumerate(partners):
                y = np.asarray(col[a:b], np.float64)
                f = np.isfinite(y)
                if f.sum() >= 2:
                    sd = float(np.nanstd(y)) or 1.0
                    y = (y - float(np.nanmean(y))) / sd
                ax.plot(
                    t,
                    y,
                    lw=0.9,
                    color=PARTNER_COLORS[k % 3],
                    label=f"related sensor {k + 1} (r = {r:+.2f})",
                )
            if partners:
                ax.legend(loc="upper left", fontsize=8, frameon=True, ncol=3)
            ax.set_xlim(t[0] - 0.5, t[-1] + 0.5)
            ax.set_title(
                "Three related sensors over the close-up span (each standardized)",
                fontsize=10,
                loc="left",
            )
            ax.set_xlabel("steps relative to the start of the shaded region", fontsize=9)
        else:
            a, b = rng[p["kind"]]
            t = np.arange(a, b) - s
            ax.axvspan(-0.5, L - 0.5, color=SHADE, alpha=0.55, lw=0, zorder=0)
            if p["kind"] == "close" and q05 is not None:
                lo, hi = q05[a:b], q95[a:b]
                fb = np.isfinite(lo) & np.isfinite(hi)
                if fb.any():
                    ax.fill_between(
                        t,
                        np.where(fb, lo, np.nan),
                        np.where(fb, hi, np.nan),
                        color=BAND,
                        alpha=0.18,
                        lw=0,
                        zorder=1,
                    )
            ax.plot(
                t,
                ver[p["version"]][a:b],
                lw=(0.9 if p["kind"] == "close" else 0.5),
                color=LINE,
                zorder=2,
            )
            ax.set_xlim(t[0] - 0.5, t[-1] + 0.5)
            ax.set_ylim(*lim[p["kind"]])
            what = (
                f"close-up (±{pc} steps)"
                if p["kind"] == "close"
                else f"long context (±{LONG_PAD} steps)"
            )
            ax.set_title(f"{p['label']} — {what}", fontsize=10, loc="left")
            if p["col"] == 0:
                ax.set_ylabel("scaled units", fontsize=9)
        ax.tick_params(labelsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, metadata={"Software": None})
    return buf.getvalue()
