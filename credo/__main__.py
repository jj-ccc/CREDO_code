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
    args = p.parse_args()
    _paper_cpu()
    import numpy as np
    from .routing import is_pulse

    x = np.load(args.dirty)
    args.out.mkdir(parents=True, exist_ok=True)
    if is_pulse(x):
        from .pulse import restore

        y = restore(x)
        flags = x != y
        mode = "beat"
    else:
        if not args.source:
            p.error("Supply the source profile for a non-waveform input.")
        from .fit import fit
        from .repair import run

        key = args.key or ("local/" + args.source + "/observation/input")
        if Path(key).is_absolute() or ".." in Path(key).parts:
            p.error("The input identifier must be relative")
        ts = np.load(args.ts) if args.ts else None
        art, mode = fit(args.dirty, args.out, args.source, key, ts)
        y, flags = run(args.dirty, art, args.out / "repair", mode)
    np.save(args.out / "repaired.npy", y)
    np.save(args.out / "flags.npy", flags)
    print(json.dumps(dict(mode=mode, shape=list(y.shape), output=str(args.out / "repaired.npy"))))


if __name__ == "__main__":
    main()
