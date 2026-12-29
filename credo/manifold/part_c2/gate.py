import numpy as np


def veto_mask(segs, type_odds_per_channel, C):
    from .engine import type_odds_table

    tom = type_odds_table(type_odds_per_channel, C) if type_odds_per_channel else {}
    out = np.zeros(len(segs), bool)
    if not tom:
        return out
    for i, sg in enumerate(segs):
        d = tom.get(int(sg.c))
        if d is not None and d.get(sg.type, 1.0) == 0.0:
            out[i] = True
    return out


def apply(segs, acc, lfdr, p, type_odds_per_channel, C):
    """acc with the vetoed segments removed (lfdr / p arrays updated in place: 1 / 0)"""
    vm = veto_mask(segs, type_odds_per_channel, C)
    if vm.any():
        acc = np.asarray(acc, bool) & ~vm
        lfdr[vm] = 1.0
        p[vm] = 0.0
    return acc
