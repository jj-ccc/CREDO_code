"""Estimate each channel from the other observed sensors and their short histories.

Two time-block folds, an auxiliary frequency band, and duration-agnostic predictions.
"""

from pathlib import Path
import json, sys, time
import numpy as np
from scipy.ndimage import uniform_filter1d
from catboost import CatBoostRegressor


from credo.proposals.repair import spread


def bands(y, kind):
    u = y.astype("f")
    avg = lambda w: uniform_filter1d(u, w, axis=0)
    short = avg(9)
    slow = avg(97)
    v = [u, short, u - short, short - slow]
    if kind == "transient":
        v = [u - short, short - slow, slow - avg(501), u - slow]
    d = np.gradient(short, axis=0)
    v += [d, uniform_filter1d(abs(u - short), 17, axis=0)]
    return np.stack(v, axis=1), slow


def train(x, base, dst, params):
    n, p = x.shape
    s = spread(x)
    m = np.nanmedian(x, axis=0)
    # Use the preceding agent estimate for possibly faulty covariates.
    # On each individual target, learn primarily from unchanged measurements.
    z = (base - m) / s
    weights = np.where(np.isfinite(x), np.where(abs(x - base) < 0.15 * s, 1.0, 0.27), 0.0)
    mode = params["mode"]
    features, slow = bands(z, mode)
    fold = np.arange(n) // params["length"] % 2
    pred = np.zeros_like(base, dtype="f")
    for c in range(p):
        keep = np.arange(p) != c
        y = z[:, c] if mode == "marginal" else z[:, c] - slow[:, c]
        block = features[:, :, keep].reshape(n, -1)
        for k in (0, 1):
            file = dst / f"col{c:02d}_fold{k}.npy"
            test = fold == k
            if not file.exists():
                idx = np.flatnonzero((~test) & (weights[:, c] > 0.001))
                low, high = np.percentile(y[idx], [0.06, 99.94])
                fit = y[idx].clip(low, high)
                if fit.std() < 1.0e-7 or np.max(block[idx].std(0)) < 1.0e-7:
                    estimate = np.full(np.sum(test), fit.mean())
                else:
                    predictor = CatBoostRegressor(
                        loss_function="RMSE",
                        iterations=params["iterations"],
                        learning_rate=0.095,
                        depth=6,
                        l2_leaf_reg=6.0,
                        rsm=0.45,
                        subsample=0.8,
                        bootstrap_type="Bernoulli",
                        thread_count=2,
                        border_count=80,
                        allow_writing_files=False,
                        random_seed=params["seed"] + c * 2 + k,
                        verbose=False,
                    )
                    predictor.fit(block[idx], fit, sample_weight=weights[idx, c])
                    estimate = predictor.predict(block[test], thread_count=2)
                tmp = dst / "working.npy"
                np.save(tmp, estimate.astype("f"))
                tmp.replace(file)
            pred[test, c] = np.load(file)
        print(time.strftime("%T"), mode, c, flush=True)
    tmp = dst / "working.npz"
    np.savez(tmp, mean=pred, center=m, scale=s)
    tmp.replace(dst / "pred.npz")


if __name__ == "__main__":
    wd = Path(sys.argv[1])
    cfg = json.loads((wd / "config.json").read_text())
    x = np.load(wd / "dirty.npy")
    y = np.load(cfg["base"])
    train(x, y, Path(cfg["folder"]), cfg["params"])
