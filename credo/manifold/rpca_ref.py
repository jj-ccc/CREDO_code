import numpy as np


def r0(dirty):
    Y = np.array(dirty, float, copy=True)
    t = np.arange(len(Y))
    for c in range(Y.shape[1]):
        m = np.isnan(Y[:, c])
        if m.any() and (~m).any():
            Y[m, c] = np.interp(t[m], t[~m], Y[~m, c])
    return Y


def robust_scale(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    s = 1.4826 * float(np.median(np.abs(v - np.median(v)))) if len(v) else 1.0
    return s if s > 0 else (float(np.std(v)) if len(v) and np.std(v) > 0 else 1.0)


def _rpca(M, Om, lam, tol=1e-6, max_iter=200):
    Mz = np.where(Om, M, 0.0)
    norm2 = np.linalg.norm(Mz, 2)
    Y = Mz / max(norm2, np.abs(Mz).max() / lam)
    mu, rho = 1.25 / norm2, 1.5
    L = np.zeros_like(Mz)
    S = np.zeros_like(Mz)
    normM = np.linalg.norm(Mz)
    for _ in range(max_iter):
        U, sv, Vt = np.linalg.svd(np.where(Om, Mz - S, L) + Y / mu, full_matrices=False)
        sv = np.maximum(sv - 1 / mu, 0)
        r = int((sv > 0).sum())
        L = (U[:, :r] * sv[:r]) @ Vt[:r]
        T_ = Mz - L + Y / mu
        S = np.where(Om, np.sign(T_) * np.maximum(np.abs(T_) - lam / mu, 0), 0.0)
        Z = np.where(Om, Mz - L - S, 0.0)
        Y = Y + mu * Z
        mu = min(mu * rho, 1e7)
        if np.linalg.norm(Z) / max(normM, 1e-12) < tol:
            break
    return L, S
