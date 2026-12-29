<p align="center"><img src="assets/cover.png" width="100%" alt="CREDO — Agentic Multivariate Time Series Cleaning via Credibility-Weighted Manifold Projection"></p>

<p align="center"><strong>Yujia Chen · Rui Sun · Huayu Mai · Tianzhu Zhang · Yongdong Zhang · Feng Wu</strong></p>
<p align="center"><a href="https://jj-ccc.github.io/CREDO/"><strong>Project page</strong></a> · <a href="#quick-start">Quick start</a> · <a href="results/benchmark.csv">Main table</a> · <a href="results/metrics.csv">Per-input scores</a> · <a href="prompts/system.txt">VLM prompt</a></p>

## What should a cleaner change?

A short spike, a sustained sensor fault and a real change of operating state can all look surprising. CREDO estimates credibility from the contaminated series, learns masked projections, and combines local, cross-channel and temporal evidence before writing a change. The waveform branch is selected from signal statistics.

<p align="center"><img src="assets/framework.png" width="100%" alt="CREDO method overview"></p>

## Quick start

Run the commands from the repository root on Linux with Python 3.11. The small CPU example fits the masked VAE on a synthetic series with a known query interval. It is a projection demonstration. The full benchmark commands follow below.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m examples.projection
```

The output is `runs/example.npz`. The scoring step is separate from fitting. Each cleaning invocation takes only the contaminated matrix and its input identifier, with optional timestamps and a source configuration.

### Reproduce a complete ECG input on CPU

Obtain `118e00.hea` and `118e00.dat` from the [Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/) and `118.hea` and `118.dat` from the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/). Keep the downloaded files under `data/nstdb` and `data/mitdb`. Use the same layout for the other eleven records.

```bash
python -m credo.data.nstdb data/nstdb/118e00 --reference data/mitdb/118 --out runs/118e00
python -m credo runs/118e00/dirty.npy --out runs/118e00/fit
python -m credo.evaluate --track C --clean runs/118e00/clean.npy --observed runs/118e00/dirty.npy --restored runs/118e00/fit/repaired.npy --flags runs/118e00/fit/flags.npy
```

For 118e00 the archive gives **R0 6.242653** and **CREDO 1.252212**. The signals are sampled at 360 Hz. The reader preserves the initial 25 minutes in mV. Scoring uses minutes 5–25, centers each two-minute block independently in each series and scales by the centered clean channel's 1.4826 MAD. An uncentered RMSE measures something different.

## Preparing the benchmark

Store a clean, time-by-channel matrix locally. A `.npy` matrix is accepted for every source. The generator also reads the ETTh1 CSV and the processed SHoTClean `.data` layout, taking the truth columns following the timestamp and observation columns. Keep timestamp order and all channels.

|Source|Steps × channels|Input|
|---|---:|---|
|Exchange|7,588 × 8|SHoTClean `exchange/exchange.data`|
|AEP|19,735 × 21|SHoTClean `UCI/AEP.data`|
|ETTh1|17,420 × 7|[ETDataset](https://github.com/zhouhaoyi/ETDataset) `ETTh1.csv`, drop the date column|
|PSM|132,481 × 25|SHoTClean `PSM/PSM.data`, train split|
|SWaT|14,996 × 26|Request July 2019 v2 from [iTrust](https://itrust.sutd.edu.sg/itrust-labs_datasets/), apply SHoTClean's 26-sensor export locally|
|Pulse recordings|540,000 × 2|WFDB records 118 and 119 at six noise levels|

SWaT and WADI readings are excluded from this repository. For Track B SWaT, run `python -m credo.data.swat_mask data/swat.xlsx --out data/exclusion.npy` on the licensed workbook and pass `--anomaly data/exclusion.npy` to the generator. Its exclusion mask is used only in fault placement.

### Noise generation

```bash
python -m credo.data.generate data/exchange.data --source Exchange --scenario r0.200 --seed 1 --out runs/row
python -m credo.data.generate data/ETTh1.csv --source ETTh1 --scenario mixed_r20 --seed 100 --out runs/mixed
```

Track A uses whole-row Gaussian perturbations with independent Python and NumPy streams. Track B includes spikes, noise bursts, stuck values, offsets, drifts, contextual faults, gaps and lags. The generator records `fam.npy` and, for Track B, `tier.npy` and `event.npy` for scoring only. [Source settings](configs/sources.json), [injection parameters](credo/data/settings.py) and [realization identifiers](results/per_input.csv) specify the benchmark. Track A test seeds are 1–10. Standard Track B development seeds are 0–2 and test seeds are 100–104. Lags are held out. Use the exact input key from the CSV for deterministic self-supervision.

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

### Frozen rules

The [router](credo/routing.py) tests recurrence ρ ≥ 0.15 and energy concentration κ ≥ 0.70 before using a source profile. Row selection uses η ≥ 0.50. The fusion trigger is 0.00385484 and the stuck-value check is 0.05786673. The active projection α is the second entry of each selected `configs` tuple in the source JSON.

|Source|Fused evidence|VAE or row|
|---|---:|---:|
|Exchange|0.40|0.01|
|AEP and SWaT|0.10|0.05|
|ETTh1 and PSM|0.05|0.05|

For the original waveform runs the upstream α values were 0.20 on 118 and 0.40 on 119. The public pulse path projects the observed stream directly and applies residual and cardiac refinement. The historical α values are included for traceability. No record identifier participates in branch selection.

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

`python scripts/benchmark.py --out runs/table.csv` aggregates the archived per-input scores. It does not train models. The method diagram and repair illustration are static paper figures. [The project page](https://jj-ccc.github.io/CREDO/) contains the interactive views. The package includes CREDO, noise generation and evaluation. Competing implementations and ablation experiments are outside its scope.

<p align="center"><img src="assets/psm.png" width="90%" alt="Example repair on PSM"></p>

## License

The authors' code is available under the [MIT License](LICENSE). Third-party datasets, model weights and dependencies retain their respective terms. Obtain source data and foundation models from the providers listed above.
