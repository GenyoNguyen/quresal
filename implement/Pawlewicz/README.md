# Multiple-Choice Knapsack with Small Items

Jakub Pawlewicz presented an exact MCKP algorithm at ESA 2026. For $n$
options and a maximum within-group weight span $w_{\max}$, the theorem
gives a pseudopolynomial running time of $O(n+w_{\max}^4)$ under the
paper's input assumptions. This Python implementation independently
implements the weight-based algorithm for one budget.
[ESA proceedings](https://doi.org/10.4230/LIPIcs.ESA.2026.29) ·
[arXiv version 1](https://arxiv.org/abs/2611.15780v1).

## Problem

Choose exactly one option $j_i$ in each group $i$ to maximize
$\sum_i p_{ij_i}$ subject to $\sum_i w_{ij_i}\le c$. Remove dominated
options when another option in the same group has no greater weight and
no smaller profit, and merge duplicates. The resulting maximum span is
$w_{\max}=\max_i(\max_j w_{ij}-\min_j w_{ij})$.

For Selective-MCKP, add a skip option $(0,0)$ to each group and use the
same solver. This can increase $w_{\max}$ substantially when all real
options have positive weight.
[Section 3](https://arxiv.org/html/2611.15780v1#S3).

## Algorithm

1. **Construct a reference assignment.** Build the upper hull of each
   group. Take upgrades whose profit-to-weight slope exceeds a threshold
   $\tau$, then take tied upgrades that still fit. Weighted selection
   finds the threshold, weighting each edge by its weight increment.
   The resulting assignment $g$ is optimal at its own weight $w(g)$ and
   leaves $c-w(g)<w_{\max}$ unused. The repair step can still consider
   options below the upper hull.
   [Section 4](https://arxiv.org/html/2611.15780v1#S4).
2. **Prune candidates by signed weight change.** Changing a group's
   option from $g$ produces a pair $(\Delta w,\Delta p)$. For each
   $\Delta w\ne0$, retain at most $2w_{\max}$ candidates with the largest
   $\Delta p$. Some optimal assignment changes fewer than $2w_{\max}$
   groups. A pruned candidate can therefore be replaced by one with the
   same weight change while preserving the group constraint. Both
   positive and negative weight changes are considered.
   [Sections 6.1–6.2](https://arxiv.org/html/2611.15780v1#S6).
3. **Repair the reference with dynamic programming.** The state $D[x]$
   stores the best profit change at weight offset $x$ relative to $g$.
   Each layer processes one group by keeping its reference option or
   choosing one change. The window is $[-W,W]$ with
   $W=w_{\max}(w_{\max}-1)$. For a retained optimal solution, the total
   increases and total magnitude of decreases are each at most $W$, so
   all of its intermediate offsets stay in the window. Apply
   $x\le c-w(g)$ in the final row to allow a weight increase to be offset
   by a later decrease.
   [Section 6.3](https://arxiv.org/html/2611.15780v1#S6.SS3).

The implementation uses median of medians for threshold selection and
candidate pruning, taking linear time per selection even with ties.
Weight-sorted groups satisfy the $O(n+w_{\max}^4)$ operation bound in
the paper's cost model. Unsorted groups require sorting. Python rational
arithmetic compares slopes exactly. With `--value-only`, two sparse
state rows use $O(w_{\max}^2)$ DP memory. Preprocessing uses $O(n)$ space,
and solution reconstruction can retain another $O(w_{\max}^4)$ nodes.

### Optimality and termination

After processing $i$ groups, $D_i[x]$ stores the largest profit increase
at total offset $x$ among paths that stay in the window. Assignments
with the same $i$ and $x$ share the same remaining choices, so only the
better profit is needed. Lemmas 7 and 8 guarantee that some original
optimum survives pruning and stays in the window. The largest value
in the final row with $x\le c-w(g)$ gives the optimum.
[Section 6, Lemmas 7–8 and Proposition 9](https://arxiv.org/html/2611.15780v1#S6).

Each group with candidates is processed once. There are at most
$4w_{\max}^2$ retained candidates and $2W+1$ states per row. If the
reference fills the entire budget, Proposition 3 allows an immediate
return. [Section 4](https://arxiv.org/html/2611.15780v1#S4).

## Run the example

Run from `implement/Pawlewicz` with Python 3.10 or later. The solver
uses the standard library and accepts an integer nonnegative
`capacity` and `groups` of integer `[weight, profit]` pairs, with
nonnegative weights.

```bash
python3 pawlewicz.py example.json
python3 pawlewicz.py example.json --value-only
python3 -m unittest -q test_pawlewicz
```

In the two-group example with budget 5, the reference takes $(0,0)$
from the first group and $(4,12)$ from the second. The DP combines a
weight increase of 3 in the first group with a decrease of 2 in the
second. The optimum selects $(3,8)$ and $(2,5)$, giving profit **13**
at weight **5**. The $(2,5)$ option lies below the second group's
upper hull. Returned option indices start at zero.

For Selective-MCKP use `--selective`. For Krajniak-format inputs with
`B` and `items` in `[profit, cost]` order, swap the fields before
calling the solver. The result uses `None` for a skipped group.

```python
from pawlewicz import solve

groups = [[(cost, profit) for profit, cost in group] for group in instance["items"]]
result = solve(groups, instance["B"], selective=True)
```

## Benchmark

The benchmark compares both exact solvers on synthetic data. Theorem 1
of Pawlewicz establishes optimality and the running-time bound.
[Theorem 1](https://arxiv.org/html/2611.15780v1#S1).

The baseline is exact DP over capacity after subtracting each group's
minimum weight. Each group has four undominated options. The benchmark
varies the group count at $w_{\max}=6$ and varies $w_{\max}$ at 128 groups,
using five seeds per configuration. Both solvers agree on the optimum
and return feasible choices in all 30 runs.

| Groups | $w_{\max}$ | Normalized capacity | Runs requiring DP repair | Pawlewicz (ms) | Capacity DP (ms) |
|---:|---:|---:|---:|---:|---:|
| 128 | 6 | 384 | 2/5 | 2.07 | 13.15 |
| 512 | 6 | 1,536 | 3/5 | 12.09 | 231.92 |
| 1,024 | 6 | 3,072 | 3/5 | 22.52 | 945.05 |
| 128 | 16 | 1,024 | 5/5 | 30.88 | 37.81 |
| 128 | 32 | 2,048 | 5/5 | 129.36 | 77.20 |
| 128 | 64 | 4,096 | 5/5 | 460.53 | 159.01 |

The table gives the median time for one solve with solution
reconstruction, measured with Python 3.12 on a Xeon Silver 4514Y.
At 128 groups, the faster method changes between $w_{\max}=16$ and
$32$ for this generator. At $w_{\max}=64$, the median peak number of
reachable repair states is 8,065, while the baseline's normalized
capacity is 4,096. [Run-level results](benchmark.csv).

```bash
python3 benchmark.py --output benchmark.csv
```
