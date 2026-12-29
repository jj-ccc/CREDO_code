"""Plot one channel of a completed examples.reproduce run, without refitting."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from credo.data.generate import load_clean
from credo.evaluate import center_ecg

INK, BLUE, ORANGE = "#162742", "#244fde", "#e66738"
MUTED, RULE, PAPER = "#53647a", "#dce3ee", "#fafbf9"


def plot_window(
    observed,
    repaired,
    clean,
    stripe,
    start,
    out,
    *,
    title,
    stripe_label="Edit flag",
    focus=None,
    estimate_name="CREDO",
):
    """Draw aligned 1D arrays with original time indices and a [0, 1] strip.

    The strip shows either final edit flags or, for the VAE example, the
    initial credibility of each reading. Only the query region is shaded.
    """
    steps = np.arange(start, start + len(observed))
    with rc_context({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK}):
        fig = Figure(figsize=(11, 4.15), facecolor=PAPER)
        fig.text(
            0.073,
            0.91,
            title,
            fontsize=18 if len(title) < 40 else 15,
            family="DejaVu Serif",
            va="center",
        )
        ax = fig.add_axes([0.08, 0.31, 0.875, 0.48], facecolor=PAPER)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE, lw=0.85)
        ax.spines[:].set_visible(False)
        ax.set_xlim(steps[0] - 0.5, steps[-1] + 0.5)
        ax.tick_params(length=0, colors=MUTED, pad=10, labelbottom=False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        if focus:
            left, right = focus
            ax.axvspan(left - 0.5, right - 0.5, color=ORANGE, alpha=0.10, lw=0)
        ax.plot(steps, observed, lw=1.45, color=ORANGE, label="Observed")
        ax.plot(steps, repaired, lw=2.2, color=BLUE, label=estimate_name)
        if clean is not None:
            ax.plot(steps, clean, lw=1.25, color=INK, ls=(0, (4, 3)), label="Clean")
        fig.legend(
            *ax.get_legend_handles_labels(),
            loc="center right",
            bbox_to_anchor=(0.968, 0.91),
            frameon=False,
            ncol=3,
            columnspacing=1.6,
            handlelength=2.2,
        )

        # A separate strip leaves the signal amplitude and time axis untouched.
        bar = fig.add_axes([0.08, 0.17, 0.875, 0.046], sharex=ax)
        bar.spines[:].set_visible(False)
        bar.set_yticks([])
        bar.set_ylim(0, 1)
        bar.xaxis.set_major_locator(MaxNLocator(nbins=9, integer=True))
        bar.ticklabel_format(axis="x", style="plain", useOffset=False)
        bar.tick_params(length=0, colors=MUTED, pad=8)
        # Merge runs of identical values so long flagged intervals render as one line.
        edges = np.r_[0, np.flatnonzero(np.diff(stripe)) + 1, len(stripe)]
        segments = [
            [(start + a - 0.5, 0.5), (start + b - 0.5, 0.5)] for a, b in zip(edges[:-1], edges[1:])
        ]
        cmap = LinearSegmentedColormap.from_list("signal", ["#e2e8f2", BLUE])
        strip = LineCollection(
            segments,
            colors=cmap(np.clip(stripe[edges[:-1]].astype(float), 0, 1)),
            lw=18,
            antialiaseds=False,
        )
        bar.add_collection(strip)
        fig.text(0.08, 0.245, stripe_label, color=INK, fontsize=10)
        fig.text(
            0.955, 0.245, "0   light      /      1   blue", color=MUTED, fontsize=9, ha="right"
        )
        fig.text(0.955, 0.034, "Time step", ha="right", color=MUTED, fontsize=9)
        if focus:
            fig.text(0.08, 0.034, f"Shaded query   {left}–{right - 1}", color=MUTED, fontsize=9)
        out.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(out, dpi=180)
        print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Input folder containing metrics.json")
    parser.add_argument("--channel", type=int, default=0, help="Zero-based column")
    parser.add_argument("--start", type=int, required=True, help="First sample to include")
    parser.add_argument("--stop", type=int, required=True, help="Exclusive upper bound")
    parser.add_argument("--clean", type=Path, help="Optional reference for Track A or B")
    parser.add_argument("--out", type=Path, default=Path("runs/window.svg"))
    args = parser.parse_args()

    key = json.loads((args.run / "metrics.json").read_text())["input"]
    track, source, scenario, _ = key.split("/")
    observed = np.load(args.run / "dirty.npy")
    repaired = np.load(args.run / "fit/repaired.npy")
    flags = np.load(args.run / "fit/flags.npy")
    clean = load_clean(args.clean) if args.clean else None
    first = 0
    if track == "C":
        # Center on the ten complete scoring blocks before taking a short window.
        first = 108000
        clean = np.load(args.run / "clean.npy")
        observed, repaired, clean = map(center_ecg, (observed, repaired, clean))
        flags = flags[first:540000]
    if not first <= args.start < args.stop <= first + len(observed):
        parser.error(f"Choose an interval within [{first}, {first + len(observed)})")
    if not 0 <= args.channel < observed.shape[1]:
        parser.error(f"Choose a channel from 0 through {observed.shape[1] - 1}")

    ix = (slice(args.start - first, args.stop - first), args.channel)
    title = f"{source}   /   {scenario}   /   Ch. {args.channel}"
    if track == "C":
        title += "   ·   centered mV"
    plot_window(
        observed[ix],
        repaired[ix],
        None if clean is None else clean[ix],
        flags[ix],
        args.start,
        args.out,
        title=title,
    )


if __name__ == "__main__":
    main()
