"""CREDO shared context. Plain dataclass; fields are filled step by step by pipeline.py."""

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

CONT, DISC, COUNT, BOUND = 0, 1, 2, 3
TYPE_NAMES = {CONT: "continuous", DISC: "discrete", COUNT: "count", BOUND: "bounded"}


@dataclass
class Ctx:
    run_id: str
    T: int
    C: int
    ts: np.ndarray
    X_raw: np.ndarray
    obs: np.ndarray
    X: np.ndarray
    X0: np.ndarray
    med: np.ndarray
    q: np.ndarray
    stats: dict = field(default_factory=dict)
    R: Optional[np.ndarray] = None
    S_rpca: Optional[np.ndarray] = None
    ctype: Optional[np.ndarray] = None
    levels: Optional[list] = None
    group: Optional[np.ndarray] = None
    groups: Optional[list] = None
    isolated: Optional[np.ndarray] = None
    partners: Optional[np.ndarray] = None
    Z: Optional[np.ndarray] = None
    u: Optional[np.ndarray] = None
    pi: Optional[np.ndarray] = None
    abs_clean: Optional[np.ndarray] = None
    susp: Optional[list] = None
    train_anchor: Optional[np.ndarray] = None
    val_anchor: Optional[np.ndarray] = None
    vol_bin: Optional[np.ndarray] = None
    w_val: Optional[np.ndarray] = None
    fold: Optional[np.ndarray] = None
    params: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def to_raw(self, Xs):
        return Xs * self.q + self.med

    def to_scaled(self, Xr):
        return (Xr - self.med) / self.q
