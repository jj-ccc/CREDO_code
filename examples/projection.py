"""CPU example of credibility-weighted masked projection on one synthetic window."""

import argparse
from pathlib import Path

import numpy as np
import torch

from credo.manifold import core, prep
from credo.manifold.part_a import channels, probes
from credo.manifold.part_b.train import train_model
from credo.manifold.pipeline import run_id_of


def signals(seed=17):
    rng = np.random.default_rng(seed)
    phase = np.arange(1024)[:, None] * (2 * np.pi / 160)
    clean = np.sin(phase + [0, 0.1, 0.25, 0.4]) + 0.18 * np.cos(3 * phase)
    observed = clean + rng.normal(0, 0.025, clean.shape)
    observed[456:492, 0] += 1.4
    observed[126:132, 2] = np.nan
    return observed, clean


def project(observed, epochs):
    run = run_id_of(observed)
    ctx, baseline = prep.prepare(observed, np.arange(len(observed)), run)
    ctx.ctype, ctx.levels = channels.channel_types(ctx)
    ctx.group, ctx.groups, ctx.isolated, ctx.partners = channels.grouping(ctx)
    ctx.Z, ctx.u = probes.probes(ctx)
    core.part_a(ctx, run, 0.95, {}, None, "0")

    # Keep the demo small. The full learning stage uses cross-fitting and agent evidence.
    visible = ctx.obs & (ctx.pi > 0) & ~ctx.val_anchor
    config = dict(epochs=epochs, batch=2, windows_per_epoch=4)
    model, info = train_model(ctx, visible, ctx.pi, "example", "cpu", cfg=config)
    # A known query interval isolates the projection step from fault localization.
    mask = ~ctx.obs | (ctx.pi == 0)
    mask[456:492, 0] = True
    values = torch.tensor(ctx.X[None], dtype=torch.float32)
    with torch.inference_mode():
        output = model(values, torch.from_numpy(~mask[None]), sample=False)
    projection = output["mean"][0].numpy() * ctx.q + ctx.med
    result = np.where(mask, projection, baseline)
    return result, ctx.pi, mask, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--figure", type=Path, help="Also render channel 0 as SVG, PNG or PDF")
    parser.add_argument("--out", type=Path, default=Path("runs/example.npz"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    observed, clean = signals()
    result, pi, mask, info = project(observed, args.epochs)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez(args.out, observed=observed, clean=clean, projected=result, credibility=pi, mask=mask)
    print(f"Optimizer steps: {info['n_steps']}")
    for label, x in (("Observed", observed), ("Projected", result)):
        error = x[456:492, 0] - clean[456:492, 0]
        print(f"{label} RMSE in the query interval: {np.sqrt(np.mean(error**2)):.4f}")
    print(f"Saved {args.out}")
    if args.figure:
        from examples.visualize import plot_window

        ix = (slice(370, 571), 0)
        plot_window(
            observed[ix],
            result[ix],
            clean[ix],
            pi[ix],
            370,
            args.figure,
            title="A masked projection   /   Channel 0",
            focus=(456, 492),
            stripe_label="Initial credibility",
            estimate_name="Projected",
        )


if __name__ == "__main__":
    main()
