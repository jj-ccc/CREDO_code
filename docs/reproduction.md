# From a source file to a score

[Repository](../README.md) · [Method guide](pipeline.md) · [All input identifiers](../results/per_input.csv)

Use the repository root as the working directory. For Tracks A and B, [start the vision worker](../README.md#full-multi-agent-runs) before fitting. Preparation, ECG repair, plotting and scoring can run on CPU.

## Fault generation

Each identifier has four fields. For `B/ETTh1/mixed_r20/test_100` the track is B, the source is ETTh1, the scenario is mixed corruption at 20% and the seed is 100. To see the exact commands for another input, pass its identifier to `python -m examples.reproduce --key KEY --dry-run`.

| Track | Scenario | Realizations |
|---|---|---|
| A | `r0.200` on Exchange, AEP, PSM and SWaT, plus nine more rates on SWaT | Seeds 1–10 |
| B | `mixed_r20` on five datasets | Test seeds 100–104 |
| B | `curve_r05`, `curve_r10` and `curve_r30` on PSM | Test seeds 100–104 |
| B | `single_CTX_r10`, `single_DRF_r10`, `single_MIS_r10`, `single_NSE_r10`, `single_OFS_r10` and `single_STK_r10` on ETTh1 and PSM | Test seeds 100–104 |
| B | `lag_r10` on Exchange, AEP, ETTh1 and PSM | Test seeds 100–104 |
| C | Records 118 and 119 with −6, 0, 6, 12, 18 and 24 dB noise | `rec_0` per recording |

### A · Whole rows

[The generator](../credo/data/generate.py) draws distinct indices starting at row 100. An independent NumPy stream adds Gaussian noise with a standard deviation of 0.3 times the absolute channel mean. Values are clipped to that channel's original range.

```bash
python -m examples.reproduce --key A/Exchange/r0.200/seed_1 --prepare-only
```

### B · Cells and intervals

[The injector](../credo/data/faults.py) combines the configuration seed, source ID, scenario code and replicate seed. It uses the channel scales and periods defined by the [source metadata](../configs/sources.json) and [injection settings](../credo/data/settings.py). SWaT also requires the [local exclusion mask](../credo/data/swat_mask.py).

To inspect the three calls separately, use the following sequence with the worker available. Each command reads the files produced by the preceding one.

```bash
source scripts/paper_env.sh
export CREDO_QUEUE="$PWD/runs/vision"
key=B/ETTh1/mixed_r20/test_100
run="runs/$key"

python -m credo.data.generate data/ETTh1.csv --source ETTh1 \
    --scenario mixed_r20 --seed 100 --out "$run"

CUDA_VISIBLE_DEVICES=1 python -m credo "$run/dirty.npy" --source ETTh1 \
    --key "$key" --out "$run/fit"

python -m credo.evaluate --track B --clean data/ETTh1.csv \
    --observed "$run/dirty.npy" --restored "$run/fit/repaired.npy" \
    --flags "$run/fit/flags.npy" --fam "$run/fam.npy"
```

For the comparison with archived scores and a plot of channel 6, use the same output root. The first command below only scores the existing fit.

```bash
python -m examples.reproduce --key "$key" --score-only
python -m examples.visualize "$run" --channel 6 --clean data/ETTh1.csv \
    --start 8803 --stop 8893 --out runs/channel6.svg
```

The labels `fam.npy` identify the fault family, with negative codes for clean positions. `event.npy` groups cells by event, while `tier.npy` records difficulty. Only `dirty.npy`, its source profile and its identifier enter the cleaning command. Optional timestamps can be supplied with `--ts`.

### C · Noise Stress Test Database

Use the [WFDB files](../README.md#reproduce-an-ecg-record-on-cpu) with record stems as arguments. The reader obtains the contaminated and reference series from different records.

```bash
run=runs/C/NSTDB/118e00/rec_0
python -m credo.data.nstdb data/nstdb/118e00 --reference data/mitdb/118 --out "$run"
python -m credo "$run/dirty.npy" --out "$run/fit"
python -m examples.reproduce --key C/NSTDB/118e00/rec_0 --score-only
```

## Score conventions

[`score`](../credo/evaluate.py) computes the root mean squared error over all included cells of one input. The unrepaired baseline R0 linearly interpolates gaps in each observed channel.

| Track | Evaluation window | Channel scale |
|---|---|---|
| A | All samples | 1, in original units |
| B | All samples | 1.4826 × clean channel MAD |
| C | Steps 108000–539999 | 1.4826 × centered clean channel MAD |

For Track C, each series is independently centered per lead within each of ten two-minute blocks before measuring error. For B and C, a channel participates if its scale is positive and at least 0.1 times its clean standard deviation.

| Field | Interpretation |
|---|---|
| `RMSE`, `R0` | Repaired and unrepaired errors on the same positions |
| `channels` | Number of retained channels |
| `FMR` | Percentage of clean positions with absolute error above 1e−8 in signal units |
| `FMR_005` | Percentage of clean positions with absolute error above 0.05 scale units |
| `F1` | Detection F1 on clean cells and finite corrupted cells whose observed error exceeds 0.05 scale units |

The [summary script](../scripts/benchmark.py) first averages input RMSE by method within each setting. It selects the lowest competing mean and reports 100 × (1 − CREDO / competitor). The overall result averages those 30 percentages.

## Resume and compare

Repeat the command with the same data, identifier, environment and output root to reuse completed stages. A separate root such as `--out runs/repeat` keeps a fresh fit independent. The [runner](../examples/reproduce.py) writes `measured`, `published` and `difference` to `metrics.json`. Differences are measured minus published, so a negative RMSE difference indicates a lower measured error.

In a repeat run for `B/ETTh1/mixed_r20/test_100` the generated data matched and R0 was 0.764736. The independent fit scored 0.415409 against the archived 0.421012. The archived table retains its original value. GPU kernels and vision responses can vary across runs.
