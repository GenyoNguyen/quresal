# Reproducing the QCE 2025 benchmark matrix

## Source code and data

The data and code availability statement in arXiv v2 links
`Damuna/QAOA-with-Grover-mixer`. The replay uses commit `fa15d73` dated
4 May 2026. Compared with its parent `0f4cb01` dated 11 July 2025,
the simulation, benchmark configurations, inputs, and archived results
are identical. The commit updates plots, instance generation, and
`.gitignore`.
[Paper's source-code statement](https://arxiv.org/html/2411.00518v2#Sx1.p2.1) ·
[Commit comparison](https://github.com/Damuna/QAOA-with-Grover-mixer/compare/0f4cb0174f6175c49839bedd3954cb2016ab09da...fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506).

The coordinates of all **210 points in Figure 3** and **134 visible
points in Figure 4** agree with the archived results at the pinned commit
to an absolute error of $1.1\times10^{-7}$ after converting axis units.
Among the 164 configurations where Very Greedy is suboptimal, Figure 4
omits 30 Copula points with zero archived probability of beating Very
Greedy. [Figure 3](https://arxiv.org/html/2411.00518v2/approximation_ratio_powell.svg) ·
[Figure 4](https://arxiv.org/html/2411.00518v2/better_than_greedy_powell.svg).

## Matrix scope

Section V-B describes limits of 34 items for QTG and 20 for Copula.
Figure 3 also plots a 35-item QTG point and Copula points at sizes
21–24. The matrix follows the plot data and contains **31 QTG
configurations** at depth 1 and **179 Copula configurations** at depths
1–10. For Copula at sizes 21–24, the numbers of depths are 7, 5, 4,
and 3, respectively. Each size uses one Jooken instance.
[Section V-B](https://arxiv.org/html/2411.00518v2#S5.SS2) ·
[Figure 3 SVG](https://arxiv.org/html/2411.00518v2/approximation_ratio_powell.svg) ·
[Plot script selecting archived `powell` results](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/plots.py#L24-L100).

The search uses 50 grid points per axis at each layer, followed by
joint BOBYQA refinement as in the C code. QTG at 33–35 items uses
`powell` to match the plotted data although the current configuration
specifies `bfgs`. For Copula at five items, the replay takes the depth-1
configuration and varies the depth to reproduce points 2–10 from
the archive.

The configuration files named for 16 and 17 items refer to each
other's inputs. The CSV takes sizes from the input itself. At 16 items,
the exact optimum and Very Greedy baseline are 1081 and 1070. At
17 items, they are 1170 and 1063.

## Results over the full matrix

The two compressed simulators evaluate all 210 configurations with the
same grid and pinned BOBYQA. QTG has a higher expected ratio than
Copula at depth 1 for all 20 common sizes. Comparing QTG at depth 1
with the best archived Copula depth, QTG leads at 18 of the 20 common
sizes. The Very Greedy ratio exceeds QTG's expected ratio on 19 of
the 20 sizes. [Comparison plot](full-matrix.pdf) ·
[31 QTG rows](qtg-compressed.csv) · [179 Copula rows](copula-compressed.csv).

Evaluating QTG at the printed C angles on 18 instances with 5–22
items gives a maximum expected-ratio error of $4.93\times10^{-7}$.
For 35 items, QTG compresses 378,862,375 leaves into 1,235 value
levels and returns a ratio of 0.919423, matching the archived result
to six decimal places. After reoptimization, 28 of 31 QTG ratios
differ by at most $5\times10^{-6}$ from the archive. The largest
difference is 1.04 percentage points at eight items, where BOBYQA
reaches two different points from the same grid initializer.
[QTG comparison at fixed angles](qtg-fixed-angles.csv) ·
[QTG compression](QTG_COMPRESSION.md).

For Copula, the median difference in expected ratio after reoptimization
is about 0.0011 percentage points. The largest difference is about
3.81 percentage points for five items at $p=10$. At identical fixed
angles, expected values and probabilities from the compressed simulator
agree with the full C simulator to floating-point error.
[Copula comparison at fixed angles](copula-fixed-angles.csv).

The original C executable completed 18 QTG and 80 Copula configurations.
Two QTG configurations with 23–24 items and a Copula attempt with 20
items at $p=10$ were stopped after several minutes before returning
results. Re-evaluating all 80 completed Copula rows at the angles
printed by C gives a maximum expected-ratio difference of
$1.13\times10^{-5}$. The printed angles use six significant digits.
[80 C Copula runs](copula-c-replays.csv) · [18 C QTG runs](qtg-fixed-angles.csv).

## Reproduce the results

From `implement/Christiansen`, install the Python dependencies listed
in the method README and use the same Linux build tools as for the C
replay. The command downloads the pinned commit and builds its NLopt
version before running both compressed simulators.

```bash
python -m upstream.replay_compressed --output-dir outputs/full-replay --workers 4
python -m upstream.plot_full_replay --input-dir outputs/full-replay \
  --output outputs/full-replay/figure.pdf
```

The following commands run selected sizes with the original C
executable. Each completed configuration has its own checkpoint.
Subsequent replays can reuse the same checkpoint directory.

```bash
python -m upstream.replay_matrix --method qtg --max-items 24 --workers 4 \
  --state-dir outputs/c-qtg/checkpoints --csv outputs/c-qtg/runs.csv
python -m upstream.replay_matrix --method copula --max-items 12 --workers 4 \
  --state-dir outputs/c-copula/checkpoints --csv outputs/c-copula/runs.csv
```

The `archived_*` columns come from the authors' repository. Rerunning
the grid and BOBYQA produces fresh angles. Comparing fixed angles checks
the simulated circuits. Reoptimization measures reproducibility of the
optimization protocol and can reach a different local optimum due to
floating-point summation order.

## QTG compression by profit

Two prefixes with the same load $L$ and profit $v$ have identical
branching rules in the QTG tree for the next item. Their probability
mass can be combined in a cell $(L,v)$ and propagated by dynamic
programming. Summing over loads after the last item gives the initial
probability $m_v$ at each profit level.

Let $|a_v\rangle$ be the normalized projection of the QTG state
$|a\rangle$ onto profit level $v$. Its initial amplitude in this basis
is $\sqrt{m_v}$. The phase multiplies every assignment at level $v$
by $e^{-i\gamma v}$. Because the mixer adds a multiple of $|a\rangle$,
the state stays in the span of the $|a_v\rangle$. Keeping one amplitude
per profit level therefore preserves expectation and the probabilities
of reaching the optimum or beating Very Greedy at fixed angles, up to
floating-point error.

## Copula compression by active mixer bits

For linear knapsack profit, the objective phase factors into a product
of phases on individual bits. At commit `fa15d73`, the two C loop bounds
restrict the mixer to bits $0,1,2,3,4,n-1$. The remaining qubits factor
out of the mixer statevector and retain their initial Bernoulli
probabilities. Summing that distribution by weight and profit gives the
contribution of each active-bit assignment to the expected feasible
profit and probability of beating Very Greedy. This identity applies to
the circuit at the pinned revision. The full-ring patch is evaluated
separately on three instances.
[Mixer loops](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/qaoa.c#L301-L318) ·
[Full-ring results](replay-ring.csv).
