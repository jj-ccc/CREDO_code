"""Restore one time series. The cleaning command accepts dirty input only."""

from argparse import ArgumentParser
from pathlib import Path
import json
import os
import platform
import shlex


def _paper_cpu():
    """Set numerical kernels before NumPy, Numba and PyTorch are imported."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        return
    cpu = Path("/proc/cpuinfo")
    if not cpu.is_file() or "avx2" not in cpu.read_text().split():
        return
    config = Path(__file__).resolve().parents[1] / "scripts" / "paper_env.sh"
    for line in config.read_text().splitlines():
        if line.startswith("export "):
            os.environ.update(item.split("=", 1) for item in shlex.split(line)[1:])


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("dirty", type=Path)
    p.add_argument("--out", type=Path, required=True, help="One new or resumed directory per input")
    p.add_argument("--source", choices=["Exchange", "AEP", "ETTh1", "PSM", "SWaT"])
    p.add_argument("--key", help="Benchmark input identifier used for deterministic random seeds")
    p.add_argument("--ts", type=Path, help="Optional 1D timestamp array")
    p.add_argument("--fs", type=float, default=360, help="Waveform sampling rate in Hz (default 360)")
    args = p.parse_args()
    _paper_cpu()
    from .api import clean_file

    y, _, mode = clean_file(
        args.dirty, args.out, source=args.source, key=args.key, ts=args.ts, fs=args.fs
    )
    print(json.dumps(dict(mode=mode, shape=list(y.shape), output=str(args.out / "repaired.npy"))))


if __name__ == "__main__":
    main()
