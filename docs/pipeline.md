# How CREDO repairs one series

[Repository](../README.md) · [Run an input](reproduction.md) · [Interactive examples](https://jj-ccc.github.io/CREDO/#examples)

Start with `dirty.npy`, a time-by-channel array. [`clean_file`](../credo/api.py) returns a repaired array in the original units, an edit mask of the same shape and the name of the chosen route. It saves the two arrays as `repaired.npy` and `flags.npy`. The reference signal and fault labels enter [scoring](../credo/evaluate.py) separately.

## 1 · Choose the representation

[The router](../credo/routing.py) measures the recurrence and concentration of short bursts in the observed series. It fills gaps just for this test, rescales first differences by their 90th absolute percentile and caps squared energy at 9. It averages the channel energies and smooths over five samples.

| Statistic | Computation | Threshold |
|---|---|---:|
| Recurrence ρ | Highest local peak of normalized energy autocorrelation over candidate lags starting at 30 and below min(3,000, T/4) | ≥ 0.15 |
| Concentration κ | Energy in the highest-energy fifth of samples divided by total energy | ≥ 0.70 |

When both conditions hold, [the pulse branch](../credo/pulse.py) projects repeating beats, estimates residual corrections and protects cardiac features. Its default sampling rate is 360 Hz. The remaining steps describe the multivariate branch.

## 2 · Estimate credibility

[Five probes](../credo/manifold/part_a/probes.py) score each observed location. They measure the absolute second difference, repeated readings, local noise energy, a robust cross-channel prediction residual and the sparse component of robust PCA.

Each probe is centered by its channel median. Its scale is 1.4826 × MAD. A zero MAD triggers a fallback to 1.4826 times the **mean** absolute deviation around that median, then to 1 if the fallback is also zero. The maximum standardized score feeds the [local false discovery rate estimate](../credo/manifold/part_a/lfdr.py). Missing cells get zero credibility.

## 3 · Learn from masked windows

[The training loop](../credo/manifold/part_b/train.py) separates eligibility, visibility and loss weight. For a continuous channel the masked reconstruction term is

$$
L_{\mathrm{rec}} = \sum_{t,c} \pi_{tc} A_{tc} H_{tc} \operatorname{Huber}_1(X_{tc}-\hat X_{tc}).
$$

- **Eligibility A** excludes missing values, zero-credibility readings, the flat runs selected by [the run detector](../credo/manifold/core_v2.py) and held-out validation anchors. The first round also restricts each model to its own fold.
- **Random mask H** hides selected eligible positions. The encoder sees the eligible positions outside that mask. Hidden eligible positions supply reconstruction targets.
- **Credibility π** weights these targets and affects window sampling. A small positive value can still be visible to the encoder. Discrete channels use cross-entropy against their nearest level.

The [hierarchical VAE](../credo/manifold/part_b/hvae.py) uses 1,024-step windows by default. The training defaults are 512 windows per epoch, 30 epochs and a batch size of 16. AdamW starts at 0.001 with cosine decay. The KL coefficient rises to 0.1 over the first five epochs with 0.1 nat of free bits per latent dimension. A finite temporal-model target, when present, adds a Huber term weighted by 0.3.

[The two rounds](../credo/manifold/core_s3.py) use held-out predictions to update credibility, incorporate available visual judgments and select anchors again. The second round fits two seeds by default. [`fit.py`](../credo/fit.py) reuses this state across the candidate scan, support estimates and final projection.

## 4 · Select a projection

The multivariate branch records its decision in `fit/route.json`. It first checks shared row evidence. Otherwise it computes the average fraction of readings with `lfdr_J3 < 0.5` over active channels.

| In order | Condition | Route |
|---|---|---|
| 1 | Row share ≥ 0.50 | `rowonly` |
| 2 | Average fraction < 0.00385484 | `q1` |
| 3 | Remaining cases | `fwide` |

In `fwide` the stuck-value rule is disabled on a channel when its long-run share is below 0.05786673. The share counts readings in runs strictly longer than the channel's 99th percentile of run lengths.

Each [source configuration](../configs/) stores the active projection α in the second field of its `configs` tuple.

| Source | `fwide` | `q1` and `rowonly` |
|---|---:|---:|
| Exchange | 0.40 | 0.01 |
| AEP and SWaT | 0.10 | 0.05 |
| ETTh1 and PSM | 0.05 | 0.05 |

The archived waveform runs recorded upstream α values of 0.20 for record 118 and 0.40 for record 119. The public pulse implementation projects the observed stream directly. Its route decision uses the two signal statistics above.

## 5 · Turn projections into edits

[`repair.run`](../credo/repair.py) passes each candidate repair to the next stage. The scheduler fits the experts needed by the selected route. Each stage writes `meta.json` to its own subdirectory under `fit/repair/`.

| Stage | Decision |
|---|---|
| [Proposals](../credo/proposals/) | Translate projected segments into candidate repairs. |
| [Learners](../credo/learners/schedule.py) | Select predictions suited to local shape, temporal context and noise. |
| [Alignment](../credo/alignment/schedule.py) | Compare the candidate with neighboring trajectories and coupled channels. |
| [Timing](../credo/timing/) | Check for a displaced interval and estimate correspondence when needed. |
| [Continuity](../credo/continuity/) | Review whole-row changes against surrounding windows. |
| [Spectral review](../credo/spectral/) | Check frequency evidence before the final decision. |
| [Refinement](../credo/refinement/) | Combine evidence, write the final values and return the edit mask. |

To inspect a completed run, `python -m examples.visualize` plots the selected channel and its edit mask. See the [input and scoring guide](reproduction.md) for a complete command.
