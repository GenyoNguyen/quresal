# IF-QAOA for 0–1 knapsack

David Bucher, Jonas Stein, Sebastian Feld, and Claudia Linnhoff-Popien use an inequality oracle to control the QAOA phase. The experiments here use **FastQAOA v0.2.0** from the published Zenodo archive. The GitHub tag points to `4a8714023dbc1ac874950e95a366e09f0dfa2a63`, where the Python package metadata reports `0.1.1`. [Physical Review A 112, 062605 (2025)](https://doi.org/10.1103/fb5m-cl9m) · [Zenodo](https://zenodo.org/records/17399560) · [GitHub tag](https://github.com/dbucher97/fast-qaoa-c/tree/v0.2.0)

## Objective and phase

For each item, $x_i$ indicates selection, $w_i$ is its weight, and $v_i$ is its value. The objective maximizes $V(x)=\sum_i v_i x_i$ subject to $\sum_i w_i x_i\le W$. IF-QAOA defines

$$g(x)=W-\sum_i w_i x_i,\qquad f(x)=-V(x),\qquad \widetilde f(x)=f(x)\mathbf{1}[g(x)\ge0].$$

A layer estimates the sign of $g$ by QPE, applies the objective phase when the state is feasible, uncomputes the QPE register, and applies the X mixer. Under the paper's convention the exact indicator gives feasible states the phase $e^{+i\gamma V(x)}$ and overweight states the phase 1. The X mixer can populate both sectors. If any feasible state has positive value, every global minimum of $\widetilde f$ solves the knapsack. [Paper, §IV.A](https://doi.org/10.1103/fb5m-cl9m) · [Objective code](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/problems/knapsack.py)

For $w=(2,3,4)$, $v=(3,4,8)$, and $W=5$, the bit strings are written in item order.

| Decision | Load | Value | Masked energy | Phase |
|---|---:|---:|---:|---|
| `110` | 5 | 7 | −7 | $e^{7i\gamma}$ |
| `001` | 4 | 8 | −8 | $e^{8i\gamma}$ |
| `101` | 6 | 11 | 0 | $1$ |

`001` is optimal. Equality is included in the feasible side of the indicator. The masked energy has multilinear representation $-3x_1-4x_2-8x_3+11x_1x_3+12x_2x_3-8x_1x_2x_3$, so the indicator can introduce degree-three terms on the original bits. Use the original objective and load when comparing its solutions with a QUBO. The companion QCE approach uses a constant penalty per violated inequality and an XY mixer for exactly one choice per group. [IF+XY, equations (19)–(20)](https://arxiv.org/html/2506.03115v2#S4.SS2.SSS2)

## Exact and finite-precision simulation

The exact branch stores $2^n$ masked energies and applies the phase directly on the decision register. A physical QPE implementation also uses an ancilla. The C backend applies $e^{+i\gamma f}$ and $e^{-i\beta X}$, so reverse the sign of $\gamma$ to use the same Hamiltonian and mixer angles as the paper. [C phase](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/src/qaoa.c#L9-L14) · [C mixer](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/src/frx.c#L49-L82)

With $M$ QPE bits, let $a_M(x)$ be the probability of classifying $x$ as feasible. After uncomputation and projection of the ancillary register onto $|0\rangle^{\otimes M}$, the retained branch multiplies each amplitude by

$$D_x(\gamma)=1-a_M(x)+a_M(x)e^{-i\gamma f(x)}.$$

The library computes $h_M=2a_M-1$ via FFT and periodic spline interpolation and applies the equivalent factor in C. The squared norm after each projection gives that layer's retention probability. Their product is $P_{\mathrm{post}}$. Per-attempt optimum probability is $P_{\mathrm{post}}P_{\star\mid\mathrm{post}}$. Ancilla postselection and feasibility under the original budget are scored separately. [Paper, §IV.C](https://doi.org/10.1103/fb5m-cl9m) · [Indicator interpolation](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/fastqaoa/indicator.py) · [Projection and normalization](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/src/qpe_qaoa.c#L9-L55)

## Run

Use Git, Make, a C compiler, uv, and liblbfgs. On Debian or Ubuntu the installer can fetch and unpack liblbfgs under `.deps/` without administrator privileges. It fetches the C source and published data from the tag and installs SciPy and toml for the imports used by the upstream scripts.

```bash
./setup.sh
.deps/fast-qaoa-c/.venv/bin/python run_demo.py
.deps/fast-qaoa-c/.venv/bin/python archive_tts.py
```

The Python 3.12 demo uses the authors' C backend. Outputs store probabilities from 0 to 1. Pass `--seed 2026 --output results-2026.csv` for a repeatable alternative sample. Exact and approximate branches use the same angles trained by L-BFGS on the masked score. [Per-instance results](results.csv)

## Local examples

The demo samples 16 six-item and 16 ten-item problems from `IntegerKnapsack.feather` with dataset seed 2025. It evaluates depths $p\in\{1,3,6\}$. The approximate branch evaluates the same angles with $M\in\{2,4,6,8\}$ and `shift=0.6`. The following variations show medians across the 16 ten-item problems at $p=6$. [Published dataset](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/data/IntegerKnapsack.feather) · [Integer QPE evaluation config](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/experiments/eval_int_main_qpe.toml)

| Method | Retention | Conditional optimum probability | Per-attempt optimum probability |
|---|---:|---:|---:|
| Exact IF | 100.00% | 9.22% | 9.22% |
| 2-bit QPE | 18.24% | 4.84% | 0.99% |
| 4-bit QPE | 49.68% | 8.60% | 4.45% |
| 6-bit QPE | 79.45% | 7.81% | 6.00% |
| 8-bit QPE | 91.58% | 8.07% | 7.30% |

The columns are aggregated independently after computing each metric per instance. Four-bit QPE has a higher conditional optimum probability than eight-bit QPE in this sample. Its lower retention reduces the per-attempt probability to 4.45% versus 7.30%. The CSV also gives feasibility and conditional RAAR. RAAR measures improvement in the expected masked value over uniform sampling, normalized by the improvement needed to reach the optimum. The archived C metric implementation adds to `energy` before initializing it. [Paper, §V.A](https://doi.org/10.1103/fb5m-cl9m) · [Archived metrics implementation](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/src/metrics.c#L22-L40)

With sampling seed 2026, the ten-item median per-attempt probabilities are 1.69%, 5.31%, 9.10%, and 9.93% for 2, 4, 6, and 8 QPE bits. Exact IF reaches 11.73%. [Seed 2026 results](results-seed2026.csv)

## Squared penalties using the authors' CLI

This configuration selects the first 16 instances at each of six and ten items. The three Hamiltonians start from $\beta_1=\gamma_1=0.1$, fit independently with L-BFGS, interpolate through $p=1,2,3,4,6$, and share the masked training score. [CLI config](author_cli.toml) · [Paper, §V.A](https://doi.org/10.1103/fb5m-cl9m)

| Phase Hamiltonian before normalization | Statevector bits |
|---|---:|
| Exact IF, $-V(x)\mathbf{1}[L(x)\le W]$ | $n$ |
| Virtual penalty, $-V(x)+\lambda\max(0,L(x)-W)^2$ | $n$ |
| Slack penalty, $-V(x)+\lambda(L(x)-y)^2$ for encoded $0\le y\le W$ | $n+\lceil\log_2(W+1)\rceil$ |

Here $L(x)=\sum_i w_i x_i$. The virtual penalty minimizes the energy over $y$ for each $x$ before simulation. The slack branch retains the ancillary bits during mixing and sums over them when scoring the decision bits. The authors' code calculates the shared $\lambda$ for the penalty branches by enumeration. [Integer knapsack implementation](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/problems/integer_knapsack.py) · [CLI](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/problems/experiment_runner.py)

```bash
PYTHONPATH="$PWD/.deps/fast-qaoa-c" .deps/fast-qaoa-c/.venv/bin/python \
  -m problems.experiment_runner author_cli.toml
```

The CLI writes `author_cli.feather` under `.deps/author-cli-masked`. Set a new TOML `path` to start an independent run.

| Phase Hamiltonian at $p=6$, ten items | Feasibility | Optimum probability | RAAR |
|---|---:|---:|---:|
| Exact IF | 96.49% | 8.14% | 0.748 |
| Virtual penalty | 87.68% | 1.03% | 0.364 |
| Slack penalty | 91.43% | 0.35% | 0.345 |

At $p=1$, the slack penalty reaches 85.38% median feasibility and 0.096% optimum probability. At $p=6$, exact IF exceeds the virtual penalty on all 16 ten-item instances. With six items at that depth, median optimum probabilities are 47.85%, 19.91%, and 14.72% in the same method order. RAAR in the CSV is $(r-r_U)/(1-r_U)$ with $r=$ `approx_ratio` and $r_U=$ `rnd_val / min_val`. Across 480 matching configurations, the largest absolute optimum-probability difference from the published `int_main3.feather` was approximately 0.34 percentage points. [Local rows](author_cli_results.csv) · [Published archive](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/results/int_main3.feather)

## Full Figure 5(c) comparison

The full replay specification uses the first 128 instances for each even item count from 6 to 22 and the exact IF and virtual penalty Hamiltonians. Each instance is fitted through $p=1,2,3,4,6,8,12,16,24,32,48,64$ with the FastQAOA FP64 C backend, initial angles of 0.1, and the CLI interpolation rule. Its 27,648 fits retain the angle vector at the 100-step limit. [Published configuration](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/experiments/int_main.toml)

Phase energies are multiplied by $n/\max(|E_{\min}|,|E_{\max}|)$ as in the CLI. The exact IF range is $n$ under that rule, compared with the $2n$ described in the article. On 144 matches at 6, 12, and 14 items, the angles match the original CLI and optimum probabilities differ by at most $1.11\times10^{-16}$. [Paper, §V.A.1](https://doi.org/10.1103/fb5m-cl9m) · [CLI normalization](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/problems/experiment_runner.py#L212-L225)

Independent fitting can reach different angles from `int_main4.feather`. For example, for the virtual penalty at $n=8$, instance 68, and $p=24$, the local runner and CLI obtain $P_*=74.33\%$, compared with the archived angle result of $0.52\%$. Both optimizations hit 100 steps. Replaying the archived angles for 90 sampled configurations reproduces the archived probabilities within $6.88\times10^{-15}$. [Published comparison archive](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/results/int_main4.feather)

The full script uses 16 CPU workers and writes one checkpoint per instance under `.deps/full-main/rows/`. TTS win rates require all 12 depths for both methods. The published archive records approximately 8,915 cumulative optimization hours, with 20- and 22-item cases accounting for almost 99%. Inspect existing progress with:

```bash
.deps/fast-qaoa-c/.venv/bin/python -B full_summary.py
tail -f .deps/full-main/run.log
```

The runner resumes from existing checkpoints and exports results after all 1,152 pairs finish.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .deps/fast-qaoa-c/.venv/bin/python \
  -B full_benchmark.py --workers 16
.deps/fast-qaoa-c/.venv/bin/python -B full_summary.py --require-complete \
  --export .deps/full-main/final.csv
```

Recomputing the paper's TTS from `int_main4.feather` gives an IF-QAOA win on **950 of 1,152 instances (82.47%)**. The metric minimizes over depth the product of circuit depth and shots needed for 99% success. It models gates and connectivity and omits angle training time. [Paper, §V.B and Appendix C](https://doi.org/10.1103/fb5m-cl9m) · [TTS data](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/results/int_main4.feather)

For approximate QPE, the separate real-weight configuration fits exact IF and reevaluates its angles. The notebook reads `qpe_main2_nft.feather` with `shift=0.4`. The article describes an offset of $\epsilon=0.5$ in integer QPE units. The local integer-knapsack configuration above uses `shift=0.6`. [Real-weight config](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/experiments/qpe_main.toml) · [Angle reevaluation](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/problems/fine_tune.py) · [QPE analysis notebook](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/notebooks/qpe_approx_analysis.ipynb)

## Qiskit integer-circuit cross-check

The published `resources_qcirc` notebook calls `qpe_layer` to count circuit depth. On $w=(1,2,2)$, $v=(2,5,6)$, $W=3$, and $M=4$, its maximum amplitude difference from an exact integer phase after the same mixer is 0.628459. Across the eight basis inputs the highest probability of a nonzero ancilla is 70.79%. Before considering QFT wire order, its offset and weight signs encode $-(W+\sum_i w_i x_i)$. [QPE helper](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/notebooks/qiskit_circuits.py#L127-L165) · [Circuit resources notebook](https://github.com/dbucher97/fast-qaoa-c/blob/v0.2.0/notebooks/resources_qcirc.ipynb)

The integer circuit in the cross-check uses $\sum_i w_i x_i-W-1$, which is negative exactly when the load is at most $W$. With a sufficient register width, the $2\pi/2^M$ grid and swapped QFT give an amplitude error of $1.49\times10^{-15}$. From the uniform state, it agrees with the C backend to $7.78\times10^{-16}$ after conversion of the mixer angle sign. [Cross-check](check_qiskit.py)

```bash
uv pip install --python .deps/fast-qaoa-c/.venv/bin/python qiskit==2.1.0
.deps/fast-qaoa-c/.venv/bin/python check_qiskit.py
```
