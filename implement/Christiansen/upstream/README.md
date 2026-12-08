# Replaying the Christiansen et al. C implementation

The replay uses three of the authors' 0–1 knapsack instances with
$n=8,10,12$. Each instance has a QTG and a Copula configuration at depth
$p=1$. Both use a $50\times50$ grid followed by NLopt's BOBYQA. The C
configuration name `powell` maps to `NLOPT_LN_BOBYQA`. The QTG bias values
are 2, 2, and 3. Copula uses $k=10$ and $\theta=-1$ in all three cases.
[Ten-item configuration](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/benchmark_instances/benchmark_instance_n10_g3.txt) ·
[Optimizer mapping](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/qaoa.c#L413-L425).

## Run the replay

On Linux, the script requires Python ≥3.10, Git, a C/C++ compiler, Make,
and CMake ≥3.16. If CMake is absent from PATH, it obtains CMake 3.31.10
through `uvx`. Each run retrieves commit
`fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506` and NLopt submodule
`7218c80c082a174c8d2c0beb45b6b8bd7b129cca`, builds from source, and runs
in a temporary directory. The script reads the authors' inputs and
archived results from the downloaded tree and writes fresh outputs to
a separate run tree.

Run from `implement/Christiansen`.

```bash
python upstream/replay.py
python upstream/replay.py --sizes 10 --csv /tmp/christiansen-n10.csv --log /tmp/christiansen-n10.log
```

The CSV records angles $\gamma,\beta$ in the C output format (`%g`,
up to six significant digits). The `archived_*` columns contain values
from the pinned commit. The run used Linux x86-64, GCC 13.3.0, CMake
3.31.10, and NLopt from the pinned submodule.
[Authors' source at the pinned commit](https://github.com/Damuna/QAOA-with-Grover-mixer/tree/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506).

## Results

Let $F^*$ be the optimum from COMBO and $F_{VG}$ the **Very Greedy**
value. Very Greedy visits items in descending profit-to-weight ratio and
continues after encountering an item that does not fit. The Copula ratio
$\mathbb E[F]/F^*$ assigns zero value to over-capacity samples. The
probability columns count feasible samples with values above $F_{VG}$.
[Very Greedy, Section III-A](https://arxiv.org/html/2411.00518v2#S3.SS1) ·
[Evaluation, Section V-B](https://arxiv.org/html/2411.00518v2#S5.SS2).

| Items | $F^*$ | $F_{VG}$ | QTG $\mathbb E[F]/F^*$ | C Copula $\mathbb E[F]/F^*$ | QTG $P(F>F_{VG})$ | C Copula $P(F>F_{VG})$ |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 928 | 859 | 0.840848 | 0.542742 | 13.6611% | 18.8063% |
| 10 | 1040 | 1038 | 0.834432 | 0.752981 | 1.0532% | 0.0000% |
| 12 | 1112 | 1104 | 0.884010 | 0.424292 | 0.7512% | 0.1121% |

QTG gives higher expected value than C Copula and lower expected value
than Very Greedy on all three instances. C Copula has a higher
probability of beating Very Greedy on the eight-item instance. Dynamic
programming with capacity 1023 finds the same optimum as COMBO for
all three. Approximation ratios and probabilities of beating Very Greedy
agree with the pinned results to six decimal places in five of the six
replays. For C Copula at $n=8$, the archived values are 0.542723 and
18.7611%. [Replay results](replay.csv).

## Copula circuit in the pinned C code

Equation (16) applies the mixer to all $n$ adjacent ring pairs. In the
C code, the loop bound `(kp->size - kp_size_even ? 3 : 2)` is parsed as
`((kp->size - kp_size_even) ? 3 : 2)`. At $n=8$ and $n=12$, the two
loop bounds are 3 and 2. With zero-based indices, the layer applies
five pairs in order: `(1,2), (3,4), (n-1,0), (0,1), (2,3)`. At $n=8$,
the omitted pairs are `(4,5), (5,6), (6,7)`. At $n=12$, seven pairs
from `(4,5)` through `(10,11)` are omitted.
[Equation (16)](https://arxiv.org/html/2411.00518v2#S3.SS4) ·
[C Copula loop](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/qaoa.c#L301-L318).

The C helper `apply_rz` uses phases $e^{\mp i\,\mathrm{angle}}$ and
receives $2\beta$ from Copula. A standard $R_Z(2\beta)$ instead gives
$e^{\mp i\beta}$. The resulting mixer parameterization changes the
angles evaluated on the grid. The C Copula column reports measurements
for the pinned release.
[`apply_rz` implementation](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/qaoa.c#L183-L192) ·
[Copula call site](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/qaoa.c#L286-L298).

The authors' repository is publicly readable. Its pinned tree has no
root license, and COMBO lists academic or noncommercial terms. The
script downloads the external code and inputs to a temporary directory
for local execution.
[Pinned source tree](https://github.com/Damuna/QAOA-with-Grover-mixer/tree/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506) ·
[COMBO terms](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/combo.c#L10-L16).

## Full-ring Copula replay

This option adds parentheses to both ternary loop bounds in the
temporary source tree. The replay retains the same instances, phase
implementation, angle convention, grid, and BOBYQA.

```bash
python upstream/replay.py --fix-copula-ring --csv /tmp/christiansen-ring.csv
```

| Items | C Copula $\mathbb E[F]/F^*$ | Full ring $\mathbb E[F]/F^*$ | C Copula $P(F>F_{VG})$ | Full ring $P(F>F_{VG})$ |
|---:|---:|---:|---:|---:|
| 8 | 0.542742 | 0.644370 | 18.8063% | 37.9389% |
| 10 | 0.752981 | 0.794302 | 0.0000% | 0.0000% |
| 12 | 0.424292 | 0.481178 | 0.1121% | 1.4148% |

The full ring increases the expected value ratio on all three instances.
For 10 items, the gap between QTG and Copula narrows from 8.15 to 4.01
percentage points. For 12 items, the full-ring Copula probability of
beating Very Greedy is 1.41%, compared with QTG's 0.75%.
[Full-ring results](replay-ring.csv).

## Replay matrix with the original C executable

`replay_matrix.py` runs each configuration independently and checkpoints
completed runs. The pinned configuration files named for 16 and 17
items refer to each other's instances. The script reads the item count
from the input itself. For five-item Copula at depths 2–10, the script
takes the depth-1 parameters and changes the depth to match archived
results. For QTG at 33–34 items, it uses BOBYQA as in the archived
results for Figures 3–4. The `config_origin` column identifies these rows.
[Configuration named for 16 items](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/benchmark_instances/benchmark_instance_n16_g4.txt) ·
[Configuration named for 17 items](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/benchmark_instances/benchmark_instance_n17_g4.txt).

```bash
python upstream/replay_matrix.py --method copula --min-items 5 --max-items 10 \
  --state-dir outputs/copula/checkpoints --csv outputs/copula/runs.csv
python upstream/replay_matrix.py --method qtg --min-items 5 --max-items 18 \
  --state-dir outputs/qtg/checkpoints --csv outputs/qtg/runs.csv
```

The C Copula CSV contains 80 fresh runs. Sizes 5–10 cover all depths
1–10. An additional 20 runs cover larger sizes, including 18 items at
depth 1 in roughly 169 seconds. Both expected ratio and probability of
beating Very Greedy agree with archived results to six decimal places
in 25 runs. At the angles printed by C, the largest absolute difference
between compressed simulation and C is $1.13\times10^{-5}$ for expected
ratio and $1.75\times10^{-4}$ for the probability of beating Very Greedy.
[80 C Copula runs](copula-c-replays.csv) ·
[Full matrix with compressed simulators](FULL_REPLAY.md).
