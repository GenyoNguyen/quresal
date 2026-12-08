# IF+XY QAOA for Multi-Knapsack and Prosumer scheduling

David Bucher et al., *Efficient QAOA Architecture for Solving Multi-Constrained Optimization Problems*, IEEE QCE 2025, pp. 356–367. [Published article](https://doi.org/10.1109/QCE65121.2025.00048) · [arXiv v2](https://arxiv.org/abs/2506.03115v2)

## Run on the published inputs

Use Python 3.11 or newer from this directory. Reuse an existing virtual environment if appropriate.

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# Fit angles from scratch with BFGS and interpolate across depths
.venv/bin/python bucher_qce_demo.py --instance data/scenario_10.lp --depth 5 --rho 20 --eta 20 --seed 2026

# Replay published angles and load the archived penalty coefficients
.venv/bin/python bucher_qce_demo.py --instance data/scenario_10.lp --depth 5 --replay
.venv/bin/python bucher_qce_demo.py --instance data/Comb1_0_increasing.lp --depth 12 --replay

# Fit and run comparisons on the bundled inputs
.venv/bin/python benchmark.py
```

The `--json` flag includes parameters and metrics. The loader accepts binary linear programs with disjoint one-hot groups, integer inequalities, and free binary variables. The simulator is capped at $2^{18}$ amplitudes. When `--rho` is omitted, the demo subtracts a relaxed lower bound from the cost of the first feasible assignment and adds a small margin. The default scoring penalty is $\eta=\rho$.

## Formulation

Let $f(x)$ be the objective to minimize and let $g_j(x)\ge 0$ be the budget inequalities. In Multi-Knapsack, each item has a one-hot choice among real bins and a dummy bin representing omission. In Prosumer scheduling, each group represents the start time of an electrical load. Both examples have multiple capacity limits.

$$
H_{\mathrm{IF}}\lvert x\rangle =
 \left(f(x)+\rho\sum_j\mathbf{1}[g_j(x)<0]\right)\lvert x\rangle.
$$

The indicator contributes a constant phase penalty for each violated inequality. Equality at the boundary is feasible. Expanding the indicator in decision bits can produce terms above quadratic order. The published circuit uses QPE to determine the sign and uncomputes its ancilla. The CPU simulator applies the resulting phase directly. [Indicator function, §IV-B2](https://arxiv.org/html/2506.03115v2#S4.SS2.SSS2)

The XY mixer starts from a $W_{d_i}$ state in each group and rotates pairs along its cycle in even, odd, and closing-edge order. A pair rotates between $\lvert01\rangle$ and $\lvert10\rangle$ by $R_X(2\beta)$ in its subspace. The mixer preserves one choice per group. With $K$ free bits, the simulator stores $2^K\prod_i d_i$ amplitudes. An inequality can still be violated because it is handled through the phase penalty. [Mixer](https://arxiv.org/html/2506.03115v2#S4.SS2.SSS1) · [Reduced simulation](https://arxiv.org/html/2506.03115v2#S4.SS3)

BFGS minimizes the expectation of $F=f+\eta\sum_j\mathbf{1}[g_j(x)<0]$, with interpolation as $p$ increases. The iteration limit is 100 at each depth. This implementation uses analytic gradients from reverse evolution. At $p=1$, the two angles are initialized uniformly between 0.25 and 0.75 after phase normalization. [Experiment settings](https://arxiv.org/html/2506.03115v2#S5.SS1) · [Interpolation, Zhou et al., Appendix B](https://arxiv.org/pdf/1812.01041#page=16)

## Replay and independent fitting

On 13 rows from four LP files, replaying the published angles yields maximum absolute differences of $1.67\times10^{-15}$ for probabilities and $3.98\times10^{-13}$ for expected $F$. The empirical convention splits each angle array into $[\boldsymbol\beta,\boldsymbol\gamma]$, flips the sign of $\beta$ in the mixer, and multiplies $\gamma$ by $N/[\max f-\min f+\rho m_{\mathrm{active}}]$. Here $N$ is the number of binary variables and $m_{\mathrm{active}}$ counts inequalities that can be individually violated in the one-hot space. The extrema of $f$ are over that space, including over-budget assignments. Prosumer uses $\rho=34$ for the phase and $\eta=245$ for scoring. [Replay rows](results/replay.csv) · [Source row references and metadata](data/upstream_reference.json)

Independent fitting uses 12 seeds from 2026 to 2037. The `rho=0` ablation disables the indicator in the phase while preserving the XY mixer, score $F$, iteration limit, and seeds. The paper's separate XY pipeline uses a quadratic penalty with slack. Runs used Python 3.12.13, NumPy 2.5.5, SciPy 1.18.1, and HiGHS 1.16.1. [Fits](results/fits.csv) · [Medians and quartiles](results/summary.csv) · [Published pipelines](https://arxiv.org/html/2506.03115v2#S4.SS2.SSS3)

On `scenario_12` at $p=10$, median $P^*$ is 89.30% with IF and below 0.01% with the phase penalty disabled. For `Comb1_0_increasing` at $p=5$, the ablation reaches a median near 100% and IF+XY reaches 68.82%. [Summary](results/summary.csv)

### Fit with the public paper settings

`refit_paper_settings.py` loads the penalty, tolerances, and iteration limits from the authors' CSV. It sets the two initial coordinates from `init_deltas` at $p=1$, uses SciPy BFGS with finite differences, and interpolates for later depths. At $p=5$, $P^*$ is 48.7262% versus the published 48.7386% on `scenario_10`, and 48.0643% versus 60.1573% on `scenario_11`. The metadata provides BFGS options and `init_deltas`. The implementation uses those public fields to configure its own initial points. [Refit data](results/paper_settings_refit.csv) · [Paper settings](https://arxiv.org/html/2506.03115v2#S5.SS1)

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python refit_paper_settings.py
```

`p_feasible` and `p_opt` sum the probabilities over feasible and optimal assignments, respectively. In Multi-Knapsack, `p90` measures the probability of sampling a feasible assignment worth at least 90% of the optimal profit. RAAR uses uniform references over all binary assignments and over the one-hot space. The demo computes the former reference exactly on small LPs. The published notebook estimates it by sampling. `shots_99` is the required number of independent shots for 99% success. The published TTS also accounts for estimated gate depth. [Metric definitions](https://arxiv.org/html/2506.03115v2#S5.SS1) · [Prosumer notebook](https://github.com/aqarios/multi-constrained-qaoa-data/blob/23caf19eb71f41812532a0b02c8f013b3a02cc69/notebooks/prosumer_problem_analysis.ipynb)

## Data and expanded benchmark

Aqarios publishes LP files, CSVs, and plotting notebooks under MIT. This implementation independently simulates ideal IF+XY evolution on the CPU. Four bundled LPs come from the published archive, three Multi-Knapsack cases and one Prosumer case. Both capacity limits can be violated in `scenario_12`. [Aqarios archive](https://github.com/aqarios/multi-constrained-qaoa-data/tree/23caf19eb71f41812532a0b02c8f013b3a02cc69) · [MIT license](data/LICENSE)

The benchmark replays published angles for all 20 Multi-Knapsack cases in Figure 4 at depths 1–10. The 200 rows agree with the published probabilities within $5.7\times10^{-15}$. At $p=10$, all 20 reach $P^*>1\%$ and $P_{90}>10\%$. The archive provides angles for `scenario_20`–`scenario_22` and LPs for the other 20 cases. [Replay results](results/upstream_replay_multi_knapsack.csv) · [Figure 4](https://arxiv.org/html/2506.03115v2#S5.SS2)

Independent BFGS fitting on 20 instances, 12 seeds, and 10 depths yields 2,400 rows. At $p=10$, the median $P^*$ exceeds 1% on 16 of the 20 instances. [Per-seed results](results/mks_fits.csv) · [Medians and quartiles](results/mks_summary.csv) · [Depth comparison](results/mks_depth_comparison.pdf)

For Prosumer, the archive supports 1,152 replay rows for 96 cases at depths 1–12. The CPU handles 72 cases and CUDA handles the remaining 24, with up to 48,720,672 amplitudes per case. Across both datasets, all 1,352 replayed rows agree within $6.33\times10^{-15}$ for probabilities and $1.73\times10^{-11}$ for expected cost. The merged Prosumer file records the backend per instance and depth. Its rows use archived angles. Independent Prosumer fits were run on the bundled example. [Merged results](results/upstream_replay_prosumer_problem_full.csv) · [CPU rows](results/upstream_replay_prosumer_problem.csv) · [CUDA rows](results/replay_prosumer_gpu.csv)

From `BucherQCE`, clone the pinned data archive and run the CPU benchmark:

```bash
git clone https://github.com/aqarios/multi-constrained-qaoa-data.git /tmp/aqarios-qce-data
git -C /tmp/aqarios-qce-data checkout --detach 23caf19eb71f41812532a0b02c8f013b3a02cc69
.venv/bin/python replay_upstream.py /tmp/aqarios-qce-data --family multi_knapsack
.venv/bin/python replay_upstream.py /tmp/aqarios-qce-data --family prosumer_problem
OPENBLAS_NUM_THREADS=1 .venv/bin/python benchmark.py --upstream-mks /tmp/aqarios-qce-data --jobs 4
uv run --no-project --with matplotlib python plot_mks.py
```

For the 24 larger Prosumer instances, extract the corrected Aqarios CSV and use the CUDA runner. `--resume` preserves completed rows from earlier runs.

```bash
qce_data=/tmp/aqarios-qce-data
qce_fixed=/tmp/aqarios-bra_red_0303_fixed.csv
git -C "$qce_data" show 92bc85cca9bea7b6b8137d18540c35f2be08ff08:results/bra_red_0303_fixed.csv > "$qce_fixed"
.venv/bin/python replay_upstream.py "$qce_data" --family prosumer_problem --prosumer-csv "$qce_fixed"
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 uv run --no-project --isolated --python 3.12 \
  --with cupy-cuda12x==14.2.0 --with scipy --with highspy \
  python gpu_replay.py "$qce_data" --prosumer-csv "$qce_fixed" --resume
```
