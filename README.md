# CICCIO — Class-Incremental Classification with Closed-form, Iteration-free Optimization

Training-free, exemplar-free time-series classification under a class-incremental
stream.  Two branches of fixed random-kernel features feed closed-form heads;
their per-sample class scores are fused.  Nothing is trained by gradient
descent, no raw sample or feature row of a past task is stored, and every shared
statistic (kernel parameters, whitening, standardiser, PCA basis) is fitted once
on the **first task's fit rows only**.

Results on the five TSCIL benchmark datasets (mean final accuracy `A_T` over 5
class orders x 5 seeds, `M = 18500`):

| dataset | A_T | 95% CI | TRACE (reported) | retained state |
|---|---|---|---|---|
| HAR | 95.78 | [95.13, 96.44] | 90.06 | 657 MiB |
| UWave | 97.87 | [97.80, 97.94] | 93.22 | 656 MiB |
| DailySports | 99.50 | [99.42, 99.59] | 98.52 | 664 MiB |
| WISDM | 81.37 | [80.70, 82.03] | 80.02 | 665 MiB |
| GrabMyo | 90.49 | [89.51, 91.46] | 82.46 | 664 MiB |
| **mean** | **93.00** | **[92.73, 93.27]** | 88.85 | 661 MiB |

The reference column is TRACE as reported by Mao et al., *TRACE: Memory-Efficient
Time Series Class-Incremental Learning via Temporal-Spectral Reconstruction*
(arXiv:2610.35727); the TS-ACL baseline (arXiv:2410.15954) reports a five-dataset
mean of 84.61.  Across the five datasets the method keeps
about 665 MiB retained (lift regenerated from its seed).  The table is rebuilt
from the per-run records in `results/` by `scripts/make_tables.py`.

## Method

**Branch G — whitened bias-free MiniRocket + per-class GMM.**
Channels `[x_w, |x|, MA(|x|, 8)]`, where `x_w = W (x - mu)` is the
Ledoit-Wolf ZCA whitening of the channel covariance of the first task's fit
rows and `MA(|x|, 8)` is the centred moving average of `|x|`.  A MiniRocket
bank (84 fixed length-9 kernels, parameters fitted on the same rows) is applied
bias-free with threshold 0 and MPV0 pooling (one column per kernel x dilation).
A per-feature standardiser and a PCA basis (64 components) fitted on those rows
project each sample to 64 dimensions.  Each class gets one full-covariance
Gaussian mixture with `K = 32` components capped at `floor(n_c / 10)`, fitted
once when the class arrives and never updated; the score is the mixture
log-likelihood.

**Branch R — PPV/MPV MiniRocket + EMG blocks + ReLU lift + recursive ridge.**
Channels `[x, |x|, MA(|x|, 8)]`; MiniRocket PPV and MPV pooled at biases fitted
on the first task's fit rows, plus eight classic EMG features per channel and
the per-sample channel-covariance features `log(x x^T / L + eps I)` (upper
triangle).  A per-feature standardiser fitted on those rows feeds a fixed
Gaussian ReLU lift `phi(z) = [relu(z R), 1]` with `R ~ N(0, 1/d)` (`M` columns,
no bias) and a constant column.  The ridge head keeps the exact recursive
sufficient statistics `G = sum phi phi^T` (packed upper triangle, float32),
`C = sum phi y^T` (float64) and the per-class counts; the penalty is re-selected
after every task by exact GCV from that state alone (`logspace(-3, 7, 41)`,
smallest lambda on ties).  Near the interpolation threshold
(`0.8 <= n/(M+1) <= 1.25`, `n` rows seen) the float32 Gram cannot resolve the
residual at small lambda; grid points whose residual is below `1e-5` of
`||Y||_F^2` are then ruled inadmissible.  This guard is only partial: choose `M`
so that the final number of rows per dataset is outside that band (all paper
configurations are).

**Fusion.** `f = w z(s_G) + (1 - w) z(s_R)` with `w = 0.75`, where `z` is the
per-sample standardisation of the score vector across the classes seen so far
(no fitted state).  Alternative `--fusion rank`.

Every number in a run is produced by a closed-form fit on the rows of the task
that just arrived plus the retained sufficient statistics; the scientific
protocol (2 classes per task, official test split for evaluation only) keeps the
test data out of every choice.

## Install

```bash
uv sync        # exact versions are pinned in uv.lock
uv run pytest -q
```

Python 3.11 and the pinned `numpy`, `scipy`, `scikit-learn`, `torch` (CPU) and
`aeon` versions are installed by `uv`.  A GPU is optional: pass
`--device cuda:0`; the solver itself always eigendecomposes the retained Gram in
float64 on the CPU.

## Data

The benchmark is the TSCIL collection of Qiao et al., *Class-incremental Learning
for Time Series: Benchmark and Evaluation* (KDD 2024),
<https://github.com/zqiao11/TSCIL> (Apache-2.0).  Its repository ships the five
datasets already segmented and labelled as pickles under `data/saved/<Dataset>/`.

Download those pickles and place four files per dataset under
`data/tscil/<Dataset>/` (or point `CICCIO_DATA_ROOT` at another root):

```
data/tscil/<Dataset>/x_train.pkl
data/tscil/<Dataset>/state_train.pkl
data/tscil/<Dataset>/x_test.pkl
data/tscil/<Dataset>/state_test.pkl
```

with `<Dataset>` one of `HAR_inertial`, `UWave`, `DailySports`, `WISDM`,
`GRABMyo`.  The loader only transposes `(N, L, C)` to `(N, C, L)`; no value is
altered.  Preprocessing is the benchmark's fixed, non-fitted input
normalisation, applied per sample when the features are built: LayerNorm over
channels for HAR and DailySports, InstanceNorm over time for UWave, identity for
WISDM and GrabMyo (the per-time-step channel LayerNorm would remove the
cross-channel amplitude information the EMG features use).

| dataset | classes | tasks | channels | length | train / test rows |
|---|---|---|---|---|---|
| HAR | 6 | 3 | 9 | 128 | 6616 / 2947 |
| UWave | 8 | 4 | 3 | 315 | 806 / 3582 |
| DailySports | 18 | 9 | 45 | 125 | 6480 / 2160 |
| WISDM | 18 | 9 | 3 | 200 | 18184 / 6062 |
| GrabMyo | 16 | 8 | 28 | 128 | 36120 / 12040 |

## Protocol

Two classes arrive per task.  Run `o` uses the class order
`np.random.RandomState(1234 + o).permutation(C)`, `o = 0..4`, with split seeds
`0..4`; each task's training rows are split per class into 80 % fit / 10 %
early-stop / 10 % validation (the closed-form heads ignore the early-stop
block).  The official test split is used for evaluation only.  The reported
metric is the final TSCIL accuracy `A_T` (mean over the per-task diagonal of the
after-task accuracy matrix); the 95 % CI is the Student-t interval with 4
degrees of freedom over the five order-level means.

## Commands

```bash
# one cell -> runs/<dataset>_o<order>_s<seed>/{metrics.json,scores.npz}
uv run python scripts/run.py --dataset wisdm --order 0 --seed 0 --m 18500 --device cuda:0

# the paper grid (skip-existing; --shard i/n splits it across processes)
uv run python scripts/run_grid.py --m 18500 --device cpu

# rebuild every table from results/ (no model is rerun)
uv run python scripts/make_tables.py
uv run python scripts/make_tables.py --check     # verify the paper means

# retained-state breakdown
uv run python scripts/memory.py --m 18500 --d-raw 20022 --n-classes 18
uv run python scripts/memory.py --run runs/wisdm_o0_s0/metrics.json
```

Ablation switches (not part of the method):

| switch | meaning |
|---|---|
| `--k 1` | one Gaussian per class instead of the 32-component mixture |
| `--g-input no_whiten` | branch-G channels `[x, \|x\|, MA(\|x\|, 8)]`, no whitening |
| `--g-input xw` | branch-G channels `[x_w]` only |
| `--g-input x` | branch-G channels `[x]` only |
| `--w` | fusion weight on branch G (z fusion only) |
| `--fusion rank` | rank-sum fusion instead of z-score fusion |
| `--m` | lift width of branch R |

Rebuilt tables (`make_tables.py`) for the ablations, the lift-width curve and the
fusion weight are computed from the same records; the K = 1 and branch-G input
tables are filled from `results/`, the fusion-weight table from saved
`scores.npz` files when a run tree is present.

## Expected numbers

`results/` holds the per-run records of the paper's runs:

| file | configuration |
|---|---|
| `results/main_m18500.csv` | method, `M = 18500`, all datasets/orders/seeds |
| `results/memory_curve.csv` | lift-width curve (`M = 2500 ... 20000`) |
| `results/expected.csv` | means asserted by `make_tables.py --check` |

The lift-width point `M = 15000` of `memory_curve.csv` is a partial curve
(whatever runs finished); it is labelled by its run count and is not part of the
main table.

## Memory

The retained state of branch R is the packed upper triangle of the float32 Gram
(`(M+1)(M+2)/2` entries, half the dense block), the float64 cross-product `C`,
the standardiser, the MiniRocket parameters and the class counts.  At
`M = 18500` that is ~650 MiB (the dense Gram would be 1.28 GiB); at
`M = 10000`, ~190 MiB.  Branch G keeps only its per-class mixtures, the PCA
basis and the standardiser: 1-10 MiB.  The ReLU projection matrix is regenerated
from its seed whenever a task's rows are lifted and freed right afterwards:
0 MiB retained (~1.5 GiB transient peak at `M = 18500`, reported separately); it
is data-free and learns nothing from the data.

## Numerical reproducibility

Kernel parameters come from aeon's `MiniRocket.fit` with a fixed seed; the
convolution, poolings, standardisation, PCA and GMM EM are deterministic given
the rows.  Float32 matrix products on a GPU and on a CPU differ in the last bits.  The
exact-GCV lambda selection runs in float64 on the CPU, but its input Gram is
accumulated in float32 on the chosen device, so a near-tie in the GCV curve can
select a neighbouring lambda.  In our check (WISDM, order 0, seed 0, `M = 10000`)
CPU and GPU chose the same lambda on 8 of 9 tasks and `A_T` differed by 0.05
points (78.68 vs 78.63).

## Citation

TODO

## License

License: MIT (see LICENSE)
