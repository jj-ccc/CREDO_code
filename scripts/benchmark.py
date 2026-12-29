"""Rebuild setting-level scores from the saved predictions' per-input errors."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

SOURCE = Path(__file__).resolve().parents[1] / "results" / "per_input.csv"


def aggregate(path):
    groups = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        methods = reader.fieldnames[4:]
        competitors = [m for m in methods if m not in {"CREDO", "R0"}]
        for row in reader:
            groups[row["track"], row["dataset"], row["setting"]].append(row)

    for (track, dataset, setting), rows in groups.items():
        scores = {m: mean(float(row[m]) for row in rows) for m in methods}
        best = min(competitors, key=scores.get)
        gain = 100 * (1 - scores["CREDO"] / scores[best])
        yield dict(
            track=track,
            dataset=dataset,
            setting=setting,
            inputs=len(rows),
            **scores,
            best_baseline=best,
            reduction_pct=gain,
        )


def plot_reductions(rows, path):
    """Render all 30 setting means, with common bar lengths across columns."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    ink, blue, grey = "#162742", "#244fde", "#53647a"
    fig = Figure(figsize=(14, 7.2), facecolor="#fafbf9")
    fig.text(0.031, 0.914, "RMSE reduction", color=ink, family="DejaVu Serif", fontsize=25)
    fig.text(
        0.031,
        0.86,
        "Against the lowest mean RMSE among 18 competitors in each setting",
        color=grey,
        fontsize=12,
    )
    gain = mean(r["reduction_pct"] for r in rows)
    fig.text(
        0.968, 0.91, f"{gain:.1f}%", color=blue, ha="right", family="DejaVu Serif", fontsize=30
    )
    fig.text(0.968, 0.86, "Mean over settings", ha="right", color=grey, fontsize=12)

    def panel(column, top, title, data):
        left = 0.031 + column * 0.322
        fig.text(left, top, title.upper(), family="DejaVu Sans Mono", fontsize=11, color=blue)
        for i, (label, value) in enumerate(data, start=1):
            y = top - i * 0.055
            fig.text(left, y, label, color=ink, fontsize=12, va="center")
            for length, color in [(1, "#e3e9f0"), (value / 100, blue)]:
                fig.add_artist(
                    Rectangle(
                        (left + 0.146, y - 0.005),
                        length * 0.092,
                        0.01,
                        color=color,
                        lw=0,
                        transform=fig.transFigure,
                    )
                )
            fig.text(
                left + 0.293,
                y,
                f"{value:.1f}%",
                color=ink,
                ha="right",
                family="DejaVu Sans Mono",
                fontsize=12,
                va="center",
            )

    def select(test, label):
        return [(label(r), r["reduction_pct"]) for r in rows if test(r)]

    def single(source):
        return select(
            lambda r: r["dataset"] == source
            and r["track"] == "B"
            and not r["setting"].startswith(("Mixed", "Time shift")),
            lambda r: r["setting"].split(" · ")[0],
        )

    def dataset(row):
        return row["dataset"]

    panel(
        0,
        0.755,
        "A    /    Row errors",
        select(
            lambda r: r["track"] == "A",
            lambda r: dataset(r) + (" · 20%" if "20%" in r["setting"] else " · 9 other rates"),
        ),
    )
    panel(
        0, 0.38, "B    /    Mixed · 20%", select(lambda r: r["setting"] == "Mixed · 20%", dataset)
    )
    panel(
        1,
        0.755,
        "B    /    Time shift · 10%",
        select(
            lambda r: r["setting"].startswith("Time shift"),
            dataset,
        ),
    )
    panel(1, 0.435, "B    /    ETTh1 · 10%", single("ETTh1"))
    panel(2, 0.755, "B    /    PSM · 10%", single("PSM"))
    panel(
        2,
        0.342,
        "B    /    PSM · Other mixtures",
        select(
            lambda r: r["setting"].startswith("Mixed") and r["setting"] != "Mixed · 20%",
            lambda r: r["setting"],
        ),
    )
    panel(
        2,
        0.117,
        "C    /    ECG noise",
        select(
            lambda r: r["track"] == "C",
            lambda r: dataset(r) + " · 6 levels",
        ),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--figure", type=Path, help="Draw the 30-setting overview (SVG, PDF or PNG)"
    )
    args = parser.parse_args()
    table = list(aggregate(args.input))
    for x in table:
        print(
            f"{x['track']}  {x['dataset']:10} {x['setting']:23} "
            f"{x['CREDO']:.6f}  vs  {x['best_baseline']:15} "
            f"{x[x['best_baseline']]:.6f}   {x['reduction_pct']:+6.2f}%"
        )
    gains = [row["reduction_pct"] for row in table]
    print(
        f"\n{sum(x['inputs'] for x in table)} inputs, "
        f"{sum(g > 0 for g in gains)}/{len(gains)} settings won, "
        f"{mean(gains):.4f}% mean reduction."
    )
    if args.figure:
        plot_reductions(table, args.figure)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    main()
