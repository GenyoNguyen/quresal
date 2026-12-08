# Multiple-Choice Knapsack Benchmark

Choose exactly one option per group. Each option is a `[weight, value]`
pair. Maximize total value under the shared `capacity`. The JSON input
accepts a single instance or an array of instances, each with a unique `id`.

```json
{
  "id": "mckp-tiny",
  "capacity": 11,
  "groups": [
    [[2, 5], [4, 8], [5, 10]],
    [[3, 6], [4, 9], [6, 13]],
    [[2, 4], [3, 7], [6, 11]]
  ]
}
```

The [54-instance dataset](../../results/mckp-pisinger-pilot-instances.json)
contains 3, 5, and 7 groups, each with three options. Each size contains three
cost–profit correlation families and six seeds (2026–2031) per family.
The Python port of Pisinger's generator in the Krajniak repository uses
`r=25` for these instances.
[Pisinger 1995](https://doi.org/10.1016/0377-2217(95)00015-I) ·
[Python port](https://github.com/jkrajniak/knapsack-hld/tree/v1.1.2).

## Methods

- **Bucher IF+XY** uses an XY mixer to preserve exactly one choice per
  group. The indicator adds a budget-violation penalty equal to the range
  of profits plus 1. The original paper evaluates multiple-knapsack
  and prosumer instances.
  [Bucher QCE paper](https://arxiv.org/html/2506.03115v2#S4).
- **Grouped AAM** uses a rank-one mixer inspired by Christiansen. Its
  initial state assigns equal amplitudes to the feasible combinations
  enumerated on the CPU.
  [Christiansen paper](https://arxiv.org/abs/2411.00518).
- **Pawlewicz and CP-SAT** solve MCKP directly. **HiGHS and Krajniak HLD**
  first assign the cheapest option in each group, breaking ties by higher
  profit, and then operate on the remaining budget. Skipping a group in
  the transformed model keeps that group's default option.
  [Pawlewicz](https://doi.org/10.4230/LIPIcs.ESA.2026.29) ·
  [Krajniak](https://doi.org/10.1111/itor.70276).

Both simulations use a one-layer circuit and the same number of angle
evaluations. The default grid has 24 points per axis. The range is
`[0, 4π)` for `gamma` after scaling the diagonal energies by their range
and `[0, 2π)` for `beta`. Each method selects angles using its own expected
energy. The CP-SAT optimum is used for scoring. Two random baselines sample
uniformly from all one-option-per-group combinations and from the budget-feasible
subset, respectively. The angle evaluation count excludes construction of the
feasible set and implementation of the oracles and state-preparation circuits.

## Reproduction

Run from the repository root. If the Krajniak source is missing, run
`bash implement/Krajniak/setup.sh`.

```bash
python -m venv .venv-mckp
.venv-mckp/bin/python -m pip install -r implement/mckp_benchmark/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-mckp/bin/python -m implement.mckp_benchmark \
  --instances results/mckp-pisinger-pilot-instances.json \
  --output-dir results/mckp-rerun
```

`results.csv` records the simulated probabilities, the number of draws that
reach the optimum, and the best solution found by each method. Option
indices in `best_choices` start at 0. `summary.csv` aggregates results by
group count. `results.json` includes the original inputs and run configuration.
