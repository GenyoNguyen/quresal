# Copula-QAOA for 0–1 knapsack

Copula-QAOA searches for the highest-value item subset below capacity
$c$. The circuit initializes each qubit with a logistic probability
derived from the greedy stopping point, applies a phase based on total
value, and uses two-qubit mixers to correlate neighboring items. An
individual measurement can exceed capacity.
[Mohseni et al., Sections III–IV](https://arxiv.org/html/2603.00260v1#S3).

## Run the demo

Run from `implement/Mohseni` with Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python copula_qaoa.py --instance example.json --depth 1 --grid 41
```

The JSON input accepts `weights`, `values`, and `capacity` as positive
integers, with 2–16 items and $c<\sum_i w_i$. The optional `steepness`
field controls the logistic slope and defaults to 8. `--depth` accepts
0–5, and `--grid` selects the number of points per angle. The search
uses $\beta\in[0,\pi)$ for the mixer and $\gamma\in[0,\pi/d)$ for the
cost phase, with $d=\gcd(v_1,\ldots,v_n)$.

Output bit strings follow the JSON item order. The ring mixer pairs items
after sorting by decreasing $v_i/w_i$, breaking ties by input order. It
uses two disjoint matching layers for even sizes and three for odd sizes.
The two-item case uses one pair block.

```bash
python copula_qaoa.py --instance example.json --depth 1 --grid 41 \
  --output example-p1.json --landscape example-landscape.csv
```

`--output` saves the angles and metrics by layer. At depth 1 or higher,
`--landscape` saves the first-layer training objective for both mixers.

## Interpret the results

The example has capacity 10. Lazy greedy stops at `1000`, with value 12.
Enumeration of all 16 choices gives optimum `0110` with weight 10 and
value 18. The $p=0$ baseline is the logistic warm-start distribution.
Both QAOA variants share the same initialization, angle grid, and rule
for keeping earlier layers fixed. The $\theta=0$ mixer factors into
single-qubit rotations and serves as the control for copula correlation.

- $P_F$ is the probability of a measurement within capacity.
- $P_*$ is the probability of obtaining the optimum $V^*$.
- $Ar=\mathbb E[V\mid F]/V^*$ is the approximation ratio conditional on
  feasibility, as defined by Equation (20).
  [Mohseni et al., Section VI.2](https://arxiv.org/html/2603.00260v1#S6.SS2).
- The training objective is $\mathbb E[V\mathbf 1_F]$ over the whole
  distribution. Infeasible samples contribute zero to this expectation.
  The reported $Ar$ uses all feasible outcomes. Some hardware
  comparisons in the paper also use the best subset of shots.
  [Mohseni et al., Sections VI.2–VI.3](https://arxiv.org/html/2603.00260v1#S6.SS2).

| Distribution | $P_F$ | $P_*$ | $Ar$ |
|---|---:|---:|---:|
| Warm start, $p=0$ | 30.90% | 4.28% | 61.68% |
| Copula, $\theta=-1$, $p=1$ | 65.08% | 59.69% | 95.22% |
| Factorized mixer, $\theta=0$, $p=1$ | 69.38% | 59.99% | 93.05% |

Copula has the higher conditional approximation ratio. The factorized
control has higher feasibility and optimum probabilities on this instance.
[Simulation output](example-p1.json) · [First-layer objective](landscape.pdf).

## Compare both mixers on 30 instances

Each instance has eight items drawn from the inversely strongly correlated
distribution in Section VI.1. The benchmark uses seeds 0–29, $k=8$,
depth $p=1$, and the same $41\times41$ angle grid for both mixers. The
table uses the median paired difference of $\theta=-1$ minus $\theta=0$.
[Mohseni et al., generator](https://arxiv.org/html/2603.00260v1#S6.SS1) ·
[Per-instance results](benchmark.csv).

| Metric | Median difference (percentage points) | Instances favoring copula |
|---|---:|---:|
| $P_F$ | −1.575 | 10/30 |
| $P_*$ | +0.057 | 19/30 |
| $Ar$ | +1.492 | 23/30 |
| $\mathbb E[V\mathbf 1_F]/V^*$ | +0.357 | 22/30 |

```bash
python benchmark.py
```

To run all 30 instances at depths 0–5, use
`python benchmark.py --depth 5`. [Results by depth](benchmark-p5.csv) ·
[Four-item example through depth 5](example-p5.json).

The grid includes $(\beta,\gamma)=(0,0)$, which leaves the state
unchanged when adding a layer. Thus, in exact arithmetic, the training
objective $S=\mathbb E[V\mathbf 1_F]$ cannot decrease. Across the 30
instances, the copula median $S/V^*$ increased from 8.36% at $p=0$ to
66.60% at $p=5$. All 30 instances improved $S$ from $p=4$ to $p=5$.
Across all 150 depth increments, 31 had lower $P_*$.

For the four-item example, the $41\times41$ grid reaches $P_*=95.70\%$
at both $p=4$ and $p=5$. The $82\times82$ grid reaches $P_*=97.55\%$ by
depth 5. Because earlier layers remain fixed, the grid can affect the
final result starting with the first layer.

## Implementation references

- The Mohseni study describes the two-qubit mixer and layerwise training
  with 20 initializations. This demo uses its phase convention, the Van Dam
  ring schedule, and a grid search on ideal statevector probabilities.
  [Mohseni et al., Section VI.3](https://arxiv.org/html/2603.00260v1#S6.SS3) ·
  [Van Dam et al., Sections 3.5–3.6](https://arxiv.org/pdf/2108.08805#page=6).
- Christiansen et al. use copula as a comparison for QTG-QAOA. Operator
  precedence in two C loop bounds at the cited revision affects the
  number of edges applied as the instance grows. This demo constructs the
  ring schedule explicitly from the item count.
  [Christiansen et al.](https://arxiv.org/abs/2411.00518) ·
  [C mixer](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/qaoa.c#L287-L331).
- The 100- and 150-qubit experiments are described in the preprint. Public
  companion resources include the Jooken generator for the 100-qubit
  instance family and a separate MaxCut warm-start notebook by coauthor
  Ibrahim Shehzad.
  [Preprint source package](https://arxiv.org/src/2603.00260v1) ·
  [Jooken generator](https://github.com/JorikJooken/knapsackProblemInstances/blob/master/README.txt) ·
  [MaxCut notebook](https://github.com/qBraid/Warm-Start-QAOA).

## Regenerate the landscape plot

```bash
python -m pip install matplotlib
python plot_landscape.py
```
