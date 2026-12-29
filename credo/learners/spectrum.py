"""Estimate the joint spectrum of visible trajectories, then condition on observed samples."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.fft import rfft, irfft
from scipy.sparse.linalg import cg, LinearOperator


def linear(x):
    t = np.arange(len(x))
    y = x.copy()
    for c, a in enumerate(x.T):
        good = np.isfinite(a)
        if good.any():
            y[~good, c] = np.interp(t[~good], t[good], a[good])
        else:
            y[:, c] = 0
    return y


class Field:
    def __init__(self, x, win=256, reg=0.08, smooth=5, cap=12.0):
        self.win = win
        T, C = x.shape
        L = win // 2
        self.n = ((T + win - 1) // win) * win
        self.window = np.sin(np.pi * (np.arange(win) + 0.5) / win).astype(np.float32)[None, :, None]
        self.T = T
        self.C = C
        # Shrink the cross spectra towards independent channels. Leave the
        # marginal temporal spectrum intact.
        z = linear(x).clip(-cap, cap)
        spec = self.analysis(z)
        cov = spec.transpose(1, 2, 0) @ spec.conj().transpose(1, 0, 2) / len(spec)
        raw = np.real(np.diagonal(cov, axis1=1, axis2=2))
        if smooth > 1:
            cov = 0.45 * cov + 0.55 * uniform_filter1d(cov, smooth, axis=0)
        diag = np.diagonal(cov.real, axis1=1, axis2=2)
        floor = np.maximum(1.0e-5, 0.02 * np.median(raw, axis=0))
        cov = cov * (1 - reg) + (reg * diag + floor)[:, None, :] * np.eye(C, dtype=np.float32)
        self.prec = np.linalg.inv(cov)
        self.diag = np.maximum(1.0e-6, np.mean(np.diagonal(self.prec.real, axis1=1, axis2=2), 0))

    def analysis(self, z):
        x = np.zeros((self.n + self.win, self.C), dtype=np.float32)
        L = self.win // 2
        x[L : L + self.T] = z
        pairs = np.lib.stride_tricks.sliding_window_view(x, self.win, axis=0)[::L].transpose(0, 2, 1)
        return rfft(self.window * pairs, axis=1)

    def action(self, z):
        a = self.analysis(z)
        p = (self.prec @ a.transpose(1, 2, 0)).transpose(2, 0, 1)
        w = irfft(p, axis=1) * self.window
        L = self.win // 2
        return (w[:-1, L:] + w[1:, :L]).reshape(-1, self.C)[: self.T]

    def predict(self, x, initial=None, iterations=28):
        hide = ~np.isfinite(x)
        base = linear(x) if initial is None else initial.copy()
        if not hide.any():
            return base
        pos = np.where(hide)
        norm = 1 / np.sqrt(self.diag[pos[1]])
        residual = -self.action(base)[pos] * norm
        free = np.zeros_like(x, dtype=np.float32)

        def apply(v):
            free[pos] = v * norm
            return self.action(free)[pos] * norm

        Q = LinearOperator((len(norm), len(norm)), apply, dtype=np.float32)
        update, info = cg(Q, residual, maxiter=iterations, rtol=1e-4)
        base[pos] += update * norm
        return base
