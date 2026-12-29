<p align="center"><img src="assets/cover.png" width="100%" alt="CREDO — Agentic Multivariate Time Series Cleaning via Credibility-Weighted Manifold Projection"></p>

<p align="center"><strong>Yujia Chen · Rui Sun · Huayu Mai · Tianzhu Zhang · Yongdong Zhang · Feng Wu</strong></p>
<p align="center"><a href="https://jj-ccc.github.io/CREDO/"><strong>Project page</strong></a> · <a href="#quick-start">Quick start</a> · <a href="#benchmark">Results</a> · <a href="#one-input-at-a-time">Reproduce</a> · <a href="docs/pipeline.md">Method guide</a> · <a href="results/metrics.csv">Per-input scores</a> · <a href="prompts/system.txt">VLM prompt</a></p>

## What should a cleaner change?

A faulty sensor and a real operating change can both produce a sudden jump. CREDO estimates the credibility of each reading from the contaminated series, learns a manifold of plausible windows and uses local, temporal and visual evidence to decide how far to move each reading.

<p align="center"><img src="assets/psm.png" width="100%" alt="A PSM offset before and after repair, in window space and over time"></p>

In this PSM example, 29 of 38 affected windows start outside the contour enclosing 90% of clean windows. All 38 end inside it after repair. The clean signal is used for this comparison only.

## Benchmark

| Track | Inputs | Settings won | Mean RMSE reduction |
|:--|--:|--:|--:|
| A · Whole rows | 130 | 5 / 5 | 55.47% |
| B · Cell faults and time shifts | 120 | 24 / 24 | 33.85% |
| C · ECG noise | 12 | 1 / 1 | 75.45% |
| **Overall** | **262** | **30 / 30** | **38.84%** |

<p align="center"><a href="https://jj-ccc.github.io/CREDO/#results"><img src="assets/benchmark.svg" alt="All 30 setting-level RMSE reductions against the best of 18 competitors" width="100%"></a></p>

Each bar compares CREDO with the strongest of 18 competitors **after** averaging RMSE on the same inputs. All 30 settings carry equal weight. R0 retains observed values and linearly fills missing readings.

[Interactive comparisons](https://jj-ccc.github.io/CREDO/#results) · [Signal examples](https://jj-ccc.github.io/CREDO/#examples) · [Main table](results/benchmark.csv) · [Input scores](results/per_input.csv)

## Quick start

| Goal | Entry point | What you need |
|---|---|---|
| Rebuild the table | [benchmark.py](scripts/benchmark.py) | Python 3.11 and the included scores |
| Inspect a masked projection | [projection.py](examples/projection.py) | CPU and the Python dependencies |
| Reproduce an input | [reproduce.py](examples/reproduce.py) | Local data, plus CUDA and a vision worker for Tracks A and B |
| Plot a repair | [visualize.py](examples/visualize.py) | One completed run |

Run these commands from the repository root. The table command uses only the Python standard library.

```bash
git clone https://github.com/jj-ccc/CREDO_code.git
cd CREDO_code
python scripts/benchmark.py --out runs/table.csv
```

For the examples, use Linux and Python 3.11. Install the dependencies once.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m examples.projection --figure runs/projection.svg
```

<p align="center"><img src="assets/projection.svg" width="100%" alt="CPU example with a known offset, its masked VAE projection and a strip of initial credibility"></p>

The CPU example adds a bias of 1.4 to channel 0 at steps 456–491. The VAE sees the surrounding channels and context during projection. The query interval is supplied so this example isolates reconstruction. In our run its RMSE fell from **1.3988 to 0.1343**. The blue strip shows initial credibility.

```python
import numpy as np

with np.load("runs/example.npz") as trial:
    query = (slice(456, 492), 0)
    for name in ("observed", "projected"):
        residual = trial[name][query] - trial["clean"][query]
        print(name, np.sqrt(np.mean(residual ** 2)))
```

## One input at a time

[The example runner](examples/reproduce.py) reads identifiers from the 262-row manifest. It prints each command and records measured scores, archived scores and differences in `metrics.json`. Only the preparation and evaluation steps use the clean reference.

### Reproduce an ECG record on CPU

Obtain `118e00.hea` and `118e00.dat` from the [Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/) and `118.hea` and `118.dat` from the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/). Keep the downloaded files under `data/nstdb` and `data/mitdb`. Use the same layout for the other eleven records.

```bash
python -m examples.reproduce --key C/NSTDB/118e00/rec_0
python -m examples.visualize runs/C/NSTDB/118e00/rec_0 --channel 0 \
    --start 108000 --stop 108720 --out runs/ecg.svg
```

| 118e00 · whole record | R0 | CREDO |
|---|---:|---:|
| Scored RMSE | 6.242653 | 1.252212 |

The plot spans 720 samples. Its upper bound is exclusive. The reader preserves the first 25 minutes in mV at 360 Hz. Scoring uses minutes 5–25, centers each two-minute block separately in each series and uses a shared scale from the centered clean signal. The plot applies this centering before slicing.

### Other pulse waveforms

Use a time-by-channel matrix, including shape `(T, 1)` for a single channel. The optional `fs` argument to `clean_file` sets the sampling rate in Hz for cardiac filtering. It defaults to 360. For a 250 Hz recording, use `clean_file("pulse.npy", "runs/pulse", fs=250)` or `python -m credo pulse.npy --out runs/pulse --fs 250`. The fixed 10–34 Hz filter requires a sampling rate above 68 Hz.

The waveform path fills gaps per channel before beat fitting and residual filtering. If the record is too short, lacks periodicity or has too few quiet beats, a supplied `source` selects the full multivariate pipeline. Without a source, the cleaner returns the original observations, marks no edits and reports the reason in the route name.

Run the [six synthetic CPU tests](tests/test_pulse.py) with `python -m unittest discover -s tests -v`.

### Select another input

```bash
# List the available scenarios and seeds for a dataset
python -m examples.reproduce --list B/ETTh1

# Inspect the three commands without loading data or models
python -m examples.reproduce --key B/ETTh1/mixed_r20/test_100 --dry-run

# Generate a noisy matrix on CPU using the local source file
python -m examples.reproduce --key B/ETTh1/mixed_r20/test_100 --prepare-only
```

With the [GPU worker](#full-multi-agent-runs) running, omit `--prepare-only` to fit and repair. Use `--score-only` to evaluate an existing run. The runner appends the key to `--out`, which defaults to `runs`. A new output root gives a fresh run.

```text
runs/B/ETTh1/mixed_r20/test_100/
├── dirty.npy                 observed time × channel matrix
├── fam.npy                   family labels for scoring
├── event.npy, tier.npy       Track B event IDs and difficulty
├── fit/
│   ├── route.json            observed statistics and selected rule
│   ├── repaired.npy          final values in input units
│   └── flags.npy             edit decisions
└── metrics.json              measured and published scores
```

[Detailed commands and scoring conventions](docs/reproduction.md) · [How the code maps to the method](docs/pipeline.md)

## Preparing the benchmark

Use `--data` to change the input directory or `--clean` to point to an existing clean matrix on Tracks A and B. The generator accepts numeric `.npy` arrays in time-by-channel order. For SHoTClean `.data` files it reads the truth columns following the timestamp and observation columns.

| Source | Steps × channels | Default path | Where to obtain it |
|---|---:|---|---|
| Exchange | 7,588 × 8 | `data/exchange.data` | SHoTClean `exchange/exchange.data` |
| AEP | 19,735 × 21 | `data/AEP.data` | SHoTClean `UCI/AEP.data` |
| ETTh1 | 17,420 × 7 | `data/ETTh1.csv` | [ETDataset](https://github.com/zhouhaoyi/ETDataset) with the date column |
| PSM | 132,481 × 25 | `data/PSM.data` | SHoTClean `PSM/PSM.data`, train split |
| SWaT | 14,996 × 26 | `data/SWaT.npy` | [iTrust](https://itrust.sutd.edu.sg/itrust-labs_datasets/), July 2019 v2, SHoTClean's 26-sensor export |
| ECG | 540,000 × 2 | `data/nstdb/` and `data/mitdb/` | [WFDB records](#reproduce-an-ecg-record-on-cpu) |

SWaT and WADI readings are excluded from this repository. For Track B SWaT, run `python -m credo.data.swat_mask data/swat.xlsx --out data/exclusion.npy` on the licensed workbook and pass `--anomaly data/exclusion.npy` to the generator. Its exclusion mask is used only in fault placement.

### Noise generation

```bash
python -m credo.data.generate data/exchange.data --source Exchange --scenario r0.200 --seed 1 --out runs/row
python -m credo.data.generate data/ETTh1.csv --source ETTh1 --scenario mixed_r20 --seed 100 --out runs/mixed
```

Track A perturbs whole rows. Track B injects individual or mixed faults, including spikes, bursts, stuck readings, offsets, drifts, contextual errors, missing values and time shifts. [The injection guide](docs/reproduction.md#fault-generation) lists the scenarios, seeds and label files.

## Full multi-agent runs

Use a CUDA environment for the cleaner. Install the CUDA build of PyTorch appropriate for your hardware. Serve [Qwen3-VL-32B-Instruct-FP8](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct-FP8) through the included worker in a separate vLLM environment. The verification run used vLLM 0.34.0 on a 48 GB GPU. Set `CREDO_QUEUE` to the same shared directory in both shells. The cleaner uses [Chronos-2](https://huggingface.co/amazon/chronos-2). Local model paths can be set with `CREDO_VLM` and `CREDO_CHRONOS`.

```bash
# Vision worker, its own environment and device
export CREDO_QUEUE="$PWD/runs/vision"
CUDA_VISIBLE_DEVICES=0 python -m credo.manifold.part_a.vlm_client --serve --root "$CREDO_QUEUE" --max-model-len 4096 --max-num-seqs 3 --limit-mm-per-prompt image=2 --gpu-memory-utilization 0.92 --mm-profile-size 1280x960 --enforce-eager --batch 12
```

```bash
# Cleaner, in the main environment
export CREDO_QUEUE="$PWD/runs/vision"
source scripts/paper_env.sh
CUDA_VISIBLE_DEVICES=1 python -m credo runs/mixed/dirty.npy --source ETTh1 --key B/ETTh1/mixed_r20/test_100 --out runs/mixed/fit
python -m credo.evaluate --track B --clean data/ETTh1.csv --observed runs/mixed/dirty.npy --restored runs/mixed/fit/repaired.npy --fam runs/mixed/fam.npy --flags runs/mixed/fit/flags.npy
```

On Linux x86-64 with AVX2, the cleaning command also loads [the paper environment](scripts/paper_env.sh) automatically. Source it before launching Python when calling individual modules directly. The original runs fixed NumPy, Numba, BLAS and PyTorch CPU dispatch. Different numerical kernels can change tied ranks, anchor membership and later predictions. Use a fresh output folder when changing this setting. Small differences can remain across GPU models or software versions.

For the whole-row example use `python -m credo runs/row/dirty.npy --source Exchange --key A/Exchange/r0.200/seed_1 --out runs/row/fit`. Use a separate output directory per input. Repeating a command reuses completed stages in that directory. A fresh directory starts a new run. The worker exits when it sees `STOP` inside its `vlm_service` directory.

## Inside CREDO

<p align="center"><img src="assets/framework.png" width="100%" alt="Learning credibility, projecting typed faults and controlling how much to write back"></p>

| Step | What to inspect | Source |
|---|---|---|
| Estimate credibility | Local shape, runs, noise, cross-channel residuals and sparse residuals | [Five probes](credo/manifold/part_a/probes.py) |
| Learn plausible windows | Masked VAE fits and agent evidence shared by subsequent projections | [Manifold fitting](credo/fit.py) |
| Choose a repair rule | Waveform recurrence, row evidence and the fraction of suspicious cells | [Routing](credo/routing.py) |
| Restore the signal | Candidate repairs, alignment, continuity, spectral review and final decisions | [Repair stages](credo/repair.py) |

The [method guide](docs/pipeline.md) follows these decisions from the first reading to the saved arrays. To use the same cleaner in Python, pass the contaminated matrix path and a dedicated output directory.

```python
from credo import clean_file

values, flags, route = clean_file(
    "runs/mixed/dirty.npy",
    "runs/mixed/fit",
    source="ETTh1",
    key="B/ETTh1/mixed_r20/test_100",
)
print(route, values.shape, flags.sum())
```

### Visual review

[Candidate selection and grouping](credo/manifold/part_a/attrib.py) ranks up to 200 candidates and clusters them into at most 40 groups. Each representative is shown twice with the version positions and time scales exchanged. See the [system prompt](prompts/system.txt), [single-image request](prompts/user_1.txt) and [paired-image request](prompts/user_2.txt). The two example panels below are generated from the same synthetic signal.

<p align="center"><img width="48%" src="prompts/example_A.png" alt="Review layout A"> <img width="48%" src="prompts/example_B.png" alt="Review layout B"></p>

## Paper results

|Resource|Contents|
|---|---|
|[Main table](results/benchmark.csv)|30 settings, including the unrepaired reference|
|[Per-input RMSE](results/per_input.csv)|262 inputs and settings, with R0|
|[Long-form scores](results/metrics.csv)|262 × 19 method rows. FMR is in percent. RVAE uses TwoStage.|
|[AegisTS logs](results/aegists_log.csv)|Operator memory errors, IPOPT availability and final actions. Unknown means the underlying log was unavailable.|
|[Training](configs/training.json) · [Refinement](configs/refinement.json)|Expert seeds, training budgets and the final combination policy|

Rebuild both the table and the overview graphic with `python scripts/benchmark.py --out runs/table.csv --figure runs/benchmark.svg`. Plotting uses Matplotlib. The release covers CREDO, corruption generation and scoring.

## License

The authors' code is available under the [MIT License](LICENSE). Third-party datasets, model weights and dependencies retain their respective terms. Obtain source data and foundation models from the providers listed above.
