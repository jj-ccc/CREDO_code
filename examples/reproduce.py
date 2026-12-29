"""Prepare, restore and score one of the 262 published inputs.

Run from the repository root. Use --list B/ETTh1 to find an input, then
--key B/ETTh1/mixed_r20/test_100 --dry-run to see the three module calls.
"""

import argparse
import csv
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = {
    "Exchange": "exchange.data",
    "AEP": "AEP.data",
    "PSM": "PSM.data",
    "ETTh1": "ETTh1.csv",
    "SWaT": "SWaT.npy",
}


def published_inputs():
    """Preserve the identifier used to seed the original generator and learner."""
    with (ROOT / "results/per_input.csv").open(encoding="utf-8-sig", newline="") as f:
        return {row["input"]: row for row in csv.DictReader(f)}


def stages(key, data, folder, clean_override=None, anomaly=None):
    """Build independent CLI calls. The cleaner only receives the observation."""
    track, source, scenario, replicate = key.split("/")
    fit = folder / "fit"
    observed = folder / "dirty.npy"
    restore = ["credo", observed, "--out", fit]
    score = [
        "credo.evaluate",
        "--track",
        track,
        "--observed",
        observed,
        "--restored",
        fit / "repaired.npy",
        "--flags",
        fit / "flags.npy",
    ]

    if track == "C":
        # The NSTDB stem encodes the reference record before 'e' and the SNR after it.
        record = scenario.split("e")[0]
        prepare = [
            "credo.data.nstdb",
            data / "nstdb" / scenario,
            "--reference",
            data / "mitdb" / record,
            "--out",
            folder,
        ]
        score += ["--clean", folder / "clean.npy"]
    else:
        # The archive stores seed_1 for row noise and test_100 for cell faults.
        seed = replicate.split("_")[-1]
        clean = clean_override or data / SOURCE_FILES[source]
        prepare = [
            "credo.data.generate",
            clean,
            "--source",
            source,
            "--scenario",
            scenario,
            "--seed",
            seed,
            "--out",
            folder,
        ]
        if track == "B" and source == "SWaT":
            prepare += ["--anomaly", anomaly or data / "exclusion.npy"]
        restore += ["--source", source, "--key", key]
        score += ["--clean", clean, "--fam", folder / "fam.npy"]
    return prepare, restore, score


def invoke(stage, dry_run, capture=False):
    """Start a fresh interpreter so the cleaner sets CPU kernels before import."""
    cmd = [sys.executable, "-m", *map(str, stage)]
    print("$", shlex.join(cmd), flush=True)
    if dry_run:
        return
    result = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE if capture else None)
    if capture:
        return json.loads(result.stdout)


def report(folder, measured, record):
    reference = {k: float(record[k]) for k in ("R0", "CREDO")}
    delta = {k: measured[m] - reference[k] for k, m in [("R0", "R0"), ("CREDO", "RMSE")]}
    output = folder / "metrics.json"
    data = dict(input=record["input"], measured=measured, published=reference, difference=delta)
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("\nRMSE       measured    published    difference")
    for name, metric in [("R0", "R0"), ("CREDO", "RMSE")]:
        print(f"{name:<8}{measured[metric]:11.6f}  {reference[name]:11.6f}  {delta[name]:+12.3g}")
    print(f"\nSaved scores in {output}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    select = p.add_mutually_exclusive_group(required=True)
    select.add_argument(
        "--list", metavar="PREFIX", nargs="?", const="", help="List all keys or a prefix"
    )
    select.add_argument("--key", help="One full input identifier from results/per_input.csv")
    p.add_argument("--data", type=Path, default=Path("data"), help="Local input directory")
    p.add_argument("--clean", type=Path, help="Override the local source matrix for A or B")
    p.add_argument("--anomaly", type=Path, help="Override the Track B SWaT exclusion mask")
    p.add_argument(
        "--out", type=Path, default=Path("runs"), help="Output root, followed by the key"
    )
    p.add_argument(
        "--dry-run", action="store_true", help="Print the commands without executing them"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--prepare-only", action="store_true", help="Create the input and stop before fitting"
    )
    mode.add_argument(
        "--score-only", action="store_true", help="Evaluate an existing fit in the same folder"
    )
    args = p.parse_args()

    records = published_inputs()
    if args.list is not None:
        for key in records:
            if key.startswith(args.list):
                print(key)
        return
    if args.key not in records:
        p.error("Unknown benchmark key. Use --list to see the available inputs.")
    if args.clean and args.key.startswith("C/"):
        p.error("Track C takes WFDB records from --data/nstdb and --data/mitdb.")
    if args.anomaly and not args.key.startswith("B/SWaT/"):
        p.error("The exclusion mask applies only to Track B SWaT.")

    folder = args.out / args.key
    prepare, restore, score = stages(args.key, args.data, folder, args.clean, args.anomaly)
    if not args.score_only:
        invoke(prepare, args.dry_run)
        if args.prepare_only:
            return
        invoke(restore, args.dry_run)
    measured = invoke(score, args.dry_run, capture=True)
    if measured is not None:
        report(folder, measured, records[args.key])


if __name__ == "__main__":
    main()
