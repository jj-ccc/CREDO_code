"""File-based Python interface to the same repair stages as the command line."""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def clean_file(
    dirty: str | Path,
    out: str | Path,
    *,
    source: str | None = None,
    key: str | None = None,
    ts: str | Path | None = None,
    fs: float = 360,
) -> tuple["np.ndarray", "np.ndarray", str]:
    """Repair one time-by-channel .npy matrix and return values, flags and route.

    Use a separate output directory for each input. Reusing it resumes the
    fitted stages of that input. The arrays are also written to repaired.npy
    and flags.npy for use by the stand-alone evaluator.

    source selects the configuration for non-waveform data. key is the
    benchmark identifier used for deterministic seeds. ts can point to a
    one-dimensional timestamp array. fs is the waveform sampling rate in Hz.
    If beat fitting fails its eligibility checks, a supplied source selects
    the full pipeline. Without a source the observation is returned unchanged
    and the route reports the reason.

    To match the paper's numerical kernels, source scripts/paper_env.sh
    before starting a Python session on Linux x86-64 with AVX2.
    """
    import numpy as np

    from .routing import is_pulse

    dirty, out = Path(dirty), Path(out)
    x = np.load(dirty)
    out.mkdir(parents=True, exist_ok=True)
    mode = None
    if is_pulse(x):
        from .pulse import restore

        y, info = restore(x, fs=fs, return_info=True)
        if "skip" not in info:
            flags = x != y
            mode = "beat"
        elif not source:
            flags = np.zeros_like(x, dtype=bool)
            mode = f"unchanged (beat skipped: {info['skip']}, no source profile)"

    if mode is None:
        if not source:
            raise ValueError("Supply the source profile for a non-waveform input.")
        from .fit import fit
        from .repair import run

        key = key or ("local/" + source + "/observation/input")
        if Path(key).is_absolute() or ".." in Path(key).parts:
            raise ValueError("The input identifier must be relative")
        timestamps = np.load(ts) if ts else None
        art, mode = fit(dirty, out, source, key, timestamps)
        y, flags = run(dirty, art, out / "repair", mode)
    np.save(out / "repaired.npy", y)
    np.save(out / "flags.npy", flags)
    return y, flags, mode
