"""Read the benchmark's first 25 minutes in mV from local WFDB files."""

from pathlib import Path
import argparse
import numpy as np


def lead_matrix(path, noisy):
    import wfdb

    r = wfdb.rdrecord(str(path), physical=False, sampto=540000)
    if r.fs != 360:
        raise ValueError("Expected a 360 Hz record")
    zero = 0 if noisy else np.array(r.baseline, dtype=float)
    return (r.d_signal.astype(float) - zero) / np.asarray(r.adc_gain, dtype=float)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("record", type=Path, help="Noisy record name without file extension")
    p.add_argument("--reference", type=Path, help="Optional MIT-BIH record for scoring")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "dirty.npy", lead_matrix(a.record, True))
    if a.reference:
        np.save(a.out / "clean.npy", lead_matrix(a.reference, False))
