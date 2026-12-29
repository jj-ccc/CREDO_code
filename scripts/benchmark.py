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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path)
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
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    main()
