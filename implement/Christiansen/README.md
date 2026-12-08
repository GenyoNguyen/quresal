# Christiansen et al. · QTG-based AAM-QAOA

The Quantum Tree Generator (QTG) prepares positive amplitudes over feasible item selections. AAM-QAOA builds its mixer from the projector onto that state and applies a phase proportional to the original profit. Both operations preserve the feasible subspace, so the ideal circuit returns feasible samples at every depth. [IEEE QCE 2025](https://doi.org/10.1109/QCE65121.2025.00011) · [arXiv v2](https://arxiv.org/html/2411.00518v2) · [Formulation, complexity, and source analysis](RESEARCH.md)

## Run the Python simulator

Run from this directory with Python 3.11 or newer. The JSON input specifies `weights`, `values`, and `capacity`. Probability and ratio outputs use the interval 0–1.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m demo --instance demo/example.json --depth 3 --bias 2
```

The eight-item example has 54 feasible assignments. Very Greedy reaches 21 and the optimum is 22. At depth 3, expected profit rises from **18.3978** to **19.2798**, and optimum probability rises from **4.6875%** to **5.9300%**. Use `--json` to include angles and evaluation counts, `--depth 0` to score the initial distribution, and `--uniform-feasible` to use a uniform state on the same feasible subspace.

## Replay the authors' C simulator

The runner requires Git, a C/C++ compiler, CMake or uvx, and network access to retrieve the pinned upstream commit and NLopt. It builds in a temporary directory and runs the published depth-one configurations for 8, 10, and 12 items.

```bash
python upstream/replay.py
```

| Items | QTG, $E[V]/V^*$ | QTG, $P(>\mathrm{VG})$ | C Copula, $E[V\mathbf{1}_{x\in S}]/V^*$ | C Copula, $P(>\mathrm{VG})$ |
|---:|---:|---:|---:|---:|
| 8 | 84.08% | 13.66% | 54.27% | 18.81% |
| 10 | 83.44% | 1.05% | 75.30% | 0.00% |
| 12 | 88.40% | 0.75% | 42.43% | 0.11% |

QTG has greater expected profit on these three instances. Very Greedy reaches 1,038 against an optimum of 1,040 on the ten-item instance, and a QTG shot improves it with 1.05% probability. The Copula loop at `fa15d73` applies five pair operations rather than the full ring at these sizes. The table records that executable. [Replay CSV](upstream/replay.csv) · [Loop and replay details](RESEARCH.md#comparison-with-the-published-code)

Correcting the loop bounds to traverse the full ring changes Copula's expected-profit ratio on the ten-item instance from 75.30% to 79.43%, reducing its gap to QTG from 8.15 to 4.01 percentage points. On the twelve-item instance, Copula's probability of beating Very Greedy rises from 0.11% to 1.41%, compared with 0.75% for QTG. All other circuit and optimizer settings follow the pinned commit. [Full-ring replay](upstream/replay-ring.csv) · [Run instructions](upstream/README.md)

The Python simulator agrees with the C simulator on feasible state counts, exact optima, and QTG expected-profit ratios within $4.79\times10^{-7}$ at the same printed angles. On the eight-item instance, $P_*\approx0.0351\%$ and $P(>\mathrm{VG})\approx13.66\%$. [Fixed-angle results](demo/fixed_angles.csv)

```bash
python -m demo.crosscheck
```

The full Figures 3–4 replay covers 210 configurations, including 31 QTG and 179 Copula points, through exact reduced simulation. QTG has higher expected profit than Copula at depth one for all 20 shared sizes. Refitting can yield different local optima from the archive, while fixed-angle replays agree with the C simulator. [Benchmark coverage, results, and commands](upstream/FULL_REPLAY.md) · [Full comparison](upstream/full-matrix.pdf)

## Instance-seed ablation

The benchmark pairs QTG with a uniform state over the same feasible subspace at $p=0,1,2$. Each size and data family has 20 seeds. Families include independent profits, profits strongly correlated with weight, and profits equal to weight. Changing the initial state also changes the mixer's projector. Both variants use a $16\times16$ grid and up to 160 evaluations per Powell refinement. Runs used Python 3.12.13, NumPy 2.5.4, SciPy 1.18.1, and Matplotlib 3.11.2.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmark.py --output-dir outputs/ablation
```

Across 180 instances, QTG at $p=0$ averages **82.09%** of optimal profit. At $p=2$, its ratio rises to **86.81%** and optimum probability rises from **6.41%** to **10.82%**. The uniform-state Grover mixer at $p=2$ reaches **72.54%**, and Very Greedy reaches **95.81%**. Across the 131 instances with suboptimal Very Greedy solutions, one QTG shot at $p=2$ beats that baseline with **19.07%** probability.

Use $E[V]/V^*$ for expected quality, $P_*$ for the probability of an exact optimum, and $P(>\mathrm{VG})$ for the probability of improving Very Greedy. As in Figure 4, the last metric averages over instances with suboptimal Very Greedy solutions. The 95% bootstrap intervals resample paired instances within each family and size. [Configuration](benchmark_config.json) · [Runs](results/runs.csv) · [Summary](results/summary.csv) · [Paired differences](results/paired_differences.csv) · [Ablation plot](results/ablation.pdf)
