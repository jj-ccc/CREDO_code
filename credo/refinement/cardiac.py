"""Self-calibrated cardiac residuals after the original beat correction."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import sosfiltfilt, butter, resample_poly


def smooth(x, n):
    return uniform_filter1d(x, int(max(1, round(n))), axis=0, mode="reflect")


def band(x, lo, hi, fs):
    return sosfiltfilt(butter(3, [lo, hi], btype="bandpass", fs=fs, output="sos"), x, axis=0)


def down(x, step):
    return resample_poly(x, 1, step, axis=0, padtype="line")


def up(x, step, n):
    return resample_poly(x, step, 1, axis=0, padtype="line")[:n]


def gate(x, rr):
    # Two latent noise states with switching cost, fitted per record.
    hf = sosfiltfilt(butter(6, 0.60, btype="highpass", output="sos"), x, axis=0)
    z0 = np.maximum(1e-7, np.median(abs(hf[::4]), axis=0))
    power = np.mean(np.minimum((hf / z0) ** 2, 24.0), axis=1)
    step = max(2, int(rr / 8))
    indices = np.arange(0, len(x), step)
    s = np.add.reduceat(power, indices) / np.diff(np.r_[indices, len(x)])
    mid = smooth(s, 120)
    p, q = np.percentile(mid, [20, 84])
    sigma = max(1.0e-6, float(np.median(abs(s - smooth(s, 13))) * 1.55))
    v = np.clip((s - 0.5 * (p + q)) * (q - p) / sigma**2, -8, 8)
    limit = 12.0
    v0 = np.zeros(len(s))
    accum = 0
    for j, u in enumerate(v):
        accum = max(-limit, min(limit, accum + u))
        v0[j] = accum
    on = np.zeros(len(s))
    on[-1] = v0[-1] > 0
    for j in range(len(s) - 2, -1, -1):
        on[j] = (v0[j] > 0) if abs(v0[j]) >= limit else on[j + 1]
    return np.repeat(on, step)[: len(x)], q / max(p, 1e-10)


def spect(z, g, fs, duration=24, blur=1.0, ratio=1.0, real=True):
    from scipy.fft import rfft, irfft
    from scipy.ndimage import gaussian_filter1d

    hop = int(fs * duration / 4)
    n = hop * 4
    area = np.hanning(n) ** 0.5
    idx = np.arange(0, len(z) + hop, hop)[:, None] + np.arange(-2 * hop, 2 * hop)
    y = np.clip(idx, 0, len(z) - 1)
    # Remove a weighted local intercept before estimating covariances.
    use = g[y].mean(1)
    raw = z[y]
    f = area[None, :, None]
    X = rfft((raw - (raw * f**2).sum(1, keepdims=True) / (f**2).sum()) * f, axis=1)
    fr = np.arange(X.shape[1]) / duration
    if (use > 0.9).sum() < 4 or (use < 0.1).sum() < 4:
        return np.zeros_like(z)

    def cov(sel):
        t = X[sel]
        # Trim atypical frames separately in each bin.
        e = np.sum(abs(t) ** 2, axis=2)
        cutoff = np.quantile(e, 0.88, axis=0)
        wt = np.minimum(1, cutoff[None, :] / (e + 1e-13))
        a = np.einsum("bfi,bfj,bf->fij", t.conj(), t, wt) / wt.sum(0).clip(0.001)[:, None, None]
        if real:
            a = a.real
        sm = a.copy()
        for low, high, s in [
            (0, 0.27, 0.8),
            (0.27, 0.85, 1.5),
            (0.85, 2.5, 2.7),
            (2.5, 7, 6),
            (7, 100, 12),
        ]:
            usef = (fr >= low) & (fr < high)
            sm[usef] = gaussian_filter1d(a, s * blur * duration / 24, axis=0)[usef]
        return sm

    a, b = cov(use > 0.90), cov(use < 0.1)
    d, v = np.linalg.eigh(a + np.eye(z.shape[1]) * 1e-12)
    U = v / np.sqrt(d[:, None, :])
    t, w = np.linalg.eigh(U.conj().transpose(0, 2, 1) @ b @ U)
    Q = U @ w
    gain = np.clip(1 - ratio * t, 0, 0.999)
    gain *= np.minimum(1, (fr / 0.105) ** 4)[:, None]
    gain *= np.where(fr >= 5, 1 / (1 + (fr / 13.0) ** 6), 1)[:, None]
    G = (Q * gain[:, None, :]) @ np.linalg.inv(Q)
    dh = irfft(np.einsum("bfi,fij->bfj", X, G), n=n, axis=1) * f
    out = np.zeros_like(z)
    for j, rr in enumerate(idx):
        ix = (rr >= 0) & (rr < len(z))
        out[rr[ix]] += dh[j, ix]
    return out / 2.0


def qrs_reference(x, y, g, rr, fs):
    """Matched pulse dictionary estimated on low-noise beats in this recording."""
    from scipy.signal import find_peaks, fftconvolve
    from scipy.cluster.vq import kmeans2

    n = len(x)
    # Use prior predictions to localize pulse complexes, independently of their heights.
    filtered = band(y, 10, 34, fs)
    peakval = np.sqrt(np.sum(filtered**2, 1))
    ix = find_peaks(peakval, distance=rr * 0.38)[0]
    ix = ix[(g[ix] < 0.1) & (ix > rr) & (ix < n - rr)]
    if len(ix) < 30:
        return np.zeros_like(x)
    ix = ix[peakval[ix] > 0.4 * np.quantile(peakval[ix], 0.75)]
    w = round(0.11 * fs)
    loc = np.arange(-w, w + 1)
    ft = filtered[ix[:, None] + loc].reshape(len(ix), -1)
    ft /= np.linalg.norm(ft, axis=1, keepdims=True).clip(0.00001)
    code, labels = kmeans2(ft, 5, minit="++", seed=0, iter=12)
    bank = []
    for j in np.argsort(-np.bincount(labels, minlength=5)):
        if np.mean(labels == j) < 0.04:
            continue
        atom = np.median(filtered[ix[labels == j, None] + loc], axis=0)
        atom /= np.linalg.norm(atom)
        bank.append(atom)

    def correlation(atom):
        a = fftconvolve(filtered, atom[::-1], axes=(0,), mode="same").sum(1)
        return (
            a
            / (smooth(np.sum(filtered * filtered, 1), len(atom)) * len(atom) + 0.002).clip(0.002) ** 0.38
        )

    if not bank:
        return np.zeros_like(x)
    corr = np.stack([correlation(u) for u in bank], 1)
    c = corr.max(1)
    best = corr.argmax(1)
    hi = float(np.median(c[ix]))
    sel = find_peaks(c, distance=rr * 0.37, height=0.31 * hi)[0]
    sel = sel[(sel > rr) & (sel < n - rr)]
    raw = sosfiltfilt(butter(3, 0.48, btype="highpass", fs=fs, output="sos"), x, axis=0)
    u = np.arange(-round(0.32 * rr), round(0.61 * rr))
    output = np.zeros_like(x)
    edge = np.clip(np.minimum((u - u[0]), (u[-1] - u)) / (0.14 * rr), 0, 1)
    for j in range(len(bank)):
        candidates = sel[best[sel] == j]
        ok = candidates[g[candidates] < 0.1]
        if len(ok) < 12:
            continue
        mean = np.median(raw[ok[:, None] + u], axis=0)
        conf = np.clip(c[candidates] / np.median(c[ok]) * 2.2 - 1.0, 0, 1)
        np.add.at(output, candidates[:, None] + u, conf[:, None, None] * edge[None, :, None] * mean)
    return output


def protect(x, y, rr, fs, amp=1.0, remove=None):
    step = max(1, round(fs / 36))
    p, level = gate(x, rr)
    g = p[::step]
    if g.mean() < 0.02 or g.mean() > 0.98:
        return y.copy(), level
    z = down(x, step)
    # Smoothly regularize event localization with the upstream cleaner.
    mix = 0.2 if remove != "upstream" else 0
    u = down(qrs_reference(x, (1 - mix) * x + mix * y, p, rr, fs), step) if remove != "pulse" else 0.0
    f = fs / step

    def make(u):
        return spect(z - u, g, f, duration=48, real=remove == "phase", ratio=1.0)

    rho = np.clip(np.log(max(1.0, level)) / np.log(10), 0, 1)
    beta = amp * (1 - 0.34 * rho**2)
    val = make(u * beta)
    if remove == "state":
        p = np.ones(len(x))
    if remove == "joint":
        # Plain time-domain pulse subspace with low frequency attenuation.
        val = band(z - u * beta, 0.08, 9, f)
    return x - p[:, None] * up(val, step, len(x)), level
