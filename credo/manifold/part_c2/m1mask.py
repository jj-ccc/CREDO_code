import numpy as np


def no_zerograd(M1, obs, pi1):
    """M1 without the zero-gradient runs: missing | pi^(1) == 0 (cells already outside M1 stay outside)"""
    return np.asarray(M1, bool) & (~np.asarray(obs, bool) | (np.asarray(pi1) == 0))


def fill_hidden(hid, M0, obs, peeled, pi=None, keep_zg=False, touch=None):
    """completion mask without the observed M0 cells; peeled segments stay hidden (accepted segments / rows are added by the
    caller afterwards). keep_zg (m1_fill_keep_zg): only the pi^(1) == 0 cells are shown, the zero-gradient runs
    (observed M0 cells with pi^(1) != 0) stay hidden. touch (m1_fill_keep_touch) = (segs, acc, rows or None): a run of such
    cells (per channel, in time) that overlaps or borders a peeled / accepted segment (or, with m1_fill_touch_rows, an
    accepted row) stays hidden whole (the same event as the accepted error); the other runs are shown. Rows are not anchors by
    default: on dev the whole Track-A gain of m1_fill_visible comes from the M1 cells bordering accepted rows.
    """
    vis = np.asarray(obs, bool) & np.asarray(M0, bool)
    if keep_zg:
        vis &= np.asarray(pi) == 0
    if touch is not None:
        vis &= ~_touching(vis, _accepted(vis.shape, peeled, *touch))
    out = np.asarray(hid, bool) & ~vis
    for s, _ in peeled:
        out[s.s : s.e, s.c] = True
    return out


def _accepted(shape, peeled, segs, acc, rows):
    A = np.zeros(shape, bool)
    for s, _ in peeled:
        A[s.s : s.e, s.c] = True
    for s, a in zip(segs, acc):
        if a:
            A[s.s : s.e, s.c] = True
    if rows is not None:
        for a_, b_ in zip(np.asarray(rows[0]).tolist(), np.asarray(rows[1]).tolist()):
            A[a_:b_, :] = True
    return A


def _touching(vis, A):
    """cells of the per-channel time runs of vis that overlap or border A (A dilated by one step)"""
    D = A.copy()
    D[1:] |= A[:-1]
    D[:-1] |= A[1:]
    out = np.zeros(vis.shape, bool)
    for c in range(vis.shape[1]):
        v = vis[:, c]
        if not v.any():
            continue
        rid = np.cumsum(np.r_[v[0], v[1:] & ~v[:-1]]) * v
        hit = np.unique(rid[v & D[:, c]])
        if hit.size:
            out[:, c] = v & np.isin(rid, hit)
    return out
