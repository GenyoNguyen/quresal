# LR-QAOA comparison with van den Heuvel et al.

For each seed, the generator draws 50 instances per size
$n=4,\ldots,20$. It samples integer weights and profits uniformly
from 1 to 10 and sets capacity to $\lfloor 0.7\sum_i w_i\rfloor$.
Instances with $\max_i w_i\ge W$ are discarded to match the paper's
assumptions. Seed `261106797` discards none and seed `20261208`
discards two.

The FP64 statevector simulations use depth $p=10$ and normalize by
the largest absolute Ising coefficient. Full slack runs through 13
items, reduced slack through 17, and slackless through 20, matching
the ranges in Figures 3, 5, and 7(a). Each run sums the probabilities
of all optimal solutions of the original knapsack. For slackless, we
average probabilities uniformly across target loads for each instance
before computing size-wise medians. [Van den Heuvel et al., Sections VI–VII](https://arxiv.org/pdf/2611.06797v1#page=10).

## Mixer sign

With $H_P$ encoding the energy $E=-F$ to be minimized, Equation (23) of
van den Heuvel et al. gives $e^{+i\beta H_D}$ for $H_D=-\sum_i X_i$,
which yields $e^{-i\beta\sum_i X_i}$. The LR-QAOA protocol cited in the
paper uses $e^{+i\beta\sum_i X_i}$ with the cost phase $e^{-i\gamma H_P}$.
On the same 850 instances from seed `261106797`, flipping only the mixer
sign changes the slackless median success probability at 10 items from
0.000862% to 5.55%.
[Equation (23)](https://arxiv.org/pdf/2611.06797v1#page=10) ·
[LR-QAOA protocol, Equations (2)–(4)](https://arxiv.org/pdf/2405.09169#page=3) ·
[LR-QAOA knapsack circuit](https://github.com/alejomonbar/LR-QAOA/blob/main/problem-Knapsack.ipynb#L118-L129).

With the sign used in the LR-QAOA protocol, slackless outperforms reduced
slack on all 700 instances per seed that have both encodings. Fitting
$P_*\propto 2^{-an}$ gives slackless median decay rates of 0.616 and 0.596
for the two seeds. Figure 7(a) gives about 0.62. For Figure 5, reduced
slack underperforms full slack on 11/500 and 15/500 instances for the two
seeds, compared with 11/500 in the paper. For Figure 3, the $v_s$ penalty
improves or matches the local results in all but six and five cases
respectively, while the paper reports improvement or ties throughout.

Each column below summarizes 50 instances at $n=10$. Published medians
were estimated by reading the vector marker positions in Figures 3, 5,
and 7(a) against their logarithmic axes.
[Published-figure values](published-lr-qaoa-medians.csv).

| Encoding | Published figure | Seed 261106797, positive sign | Seed 20261208, positive sign |
|---|---:|---:|---:|
| Full slack, $v_s$ penalty | 0.0355% | 0.0972% | 0.1045% |
| Reduced slack, $v_{\max}$ penalty | 0.0649% | 0.3210% | 0.2532% |
| Reduced slack, $v_s$ penalty | 0.1171% | 0.3620% | 0.3236% |
| Slackless | 8.95% | 5.55% | 6.29% |

The new instances reproduce the Figure 7(a) trend with the sign in the
original LR-QAOA protocol. The medians differ, and the mixer sign in the
authors' figure-generation code remains unverified. Figure 7(b) requires
its specific 16-item instance. Figures 4, 6, and 8 report Advantage2
results outside this statevector comparison. [Preprint, version 1](https://arxiv.org/pdf/2611.06797v1).

## Rerun

Run from `implement/Heuvel` and choose a fresh output directory. Set
`--mixer-sign -1` for the negative sign, or add `--seed 20261208` for the
second instance set.

```bash
uv run --no-project --isolated --python 3.12 --with cupy-cuda12x==14.2.0 \
  python -B reproduce_lr_qaoa.py --backend cuda --mixer-sign 1 \
  --output-dir results/rerun-lr-qaoa-positive
```

[First seed, negative sign](lr-qaoa-paper-protocol/probabilities.csv) ·
[First seed, positive sign](lr-qaoa-mixer-sign-sensitivity/probabilities.csv) ·
[Second seed, positive sign](lr-qaoa-second-seed/probabilities.csv).
