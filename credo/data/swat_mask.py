"""Create the exclusion mask locally from licensed July 2019 SWaT timestamps."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

INTERVALS = [
    ("15:08:46", "15:10:31"),
    ("15:15:00", "15:19:32"),
    ("15:26:57", "15:30:48"),
    ("15:38:50", "15:46:20"),
    ("15:54:00", "15:56:00"),
    ("16:02:56", "16:16:18"),
]


def exclusions(path):
    raw = pd.read_excel(path, skiprows=1, header=0).iloc[1:, 0].astype(str)
    t = (
        pd.to_datetime(raw, utc=True, format="ISO8601")
        .dt.tz_convert("Asia/Singapore")
        .dt.tz_localize(None)
    )
    mask = np.zeros(len(t), bool)
    for a, b in INTERVALS:
        mask |= t.between("2019-07-20 " + a, "2019-07-20 " + b).to_numpy()
    return mask


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("xlsx", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, exclusions(args.xlsx))
