# Shared 0–1 Knapsack Benchmark

Run from the repository root. This command sends the same instance to van
den Heuvel's LR-QAOA, Bucher PRA's IF-QAOA, and Bucher QCE's IF+XY.

```bash
python -m implement.knapsack_benchmark \
  --instance implement/Heuvel/example.json \
  --config implement/knapsack_benchmark/example_config.json \
  --output-dir results/knapsack-depth1
```

Choose a new output directory for each run. Pass multiple JSON files after
`--instance` to evaluate several inputs. The default without `--config`
runs all three methods at depth 1.

## Equivalent representations of a 0–1 instance

```bash
python -m implement.knapsack_benchmark \
  --instance implement/Heuvel/example.json \
  --config implement/knapsack_benchmark/converted_config.json \
  --export-inputs \
  --output-dir results/knapsack-converted-depth1
```

The [conversion configuration](converted_config.json) runs seven methods.
Bucher QCE runs twice to compare its two encodings.

| Runner | Representation of the same 0–1 instance | Exported input |
|---|---|---|
| Heuvel, Bucher PRA, Mohseni, Christiansen | One take-or-skip bit per item. | `knapsack_01.json` |
| Pawlewicz | MCKP group `[[0, 0], [weight, value]]` per item, with the original budget. | `mckp.json` |
| Krajniak | Selective-MCKP with one real option per group and the native skip behavior. Options use `[value, weight]` order. | `smckp.json` |
| Bucher QCE | A take-or-skip one-hot MCKP, or an MKP reduced to one bin with the original capacity. | `mckp.lp`, `mkp_single_bin.lp` |

The three conversions preserve the original selections, total weight, and
total profit. Option 0 in an MCKP group skips the item. In single-bin MKP,
placing the item in the bin selects it. Inputs for the example are saved
under `inputs/001/`. For multiple instances, see `exports` in `results.json`
for the file associated with each ID. The Krajniak schema requires a
positive budget, so the runner exports `smckp.json` when `capacity > 0`.

Bucher QCE checks that the decoded state set matches the original 0–1
decisions before running. The two encodings use the same depth and
seed with `penalty_policy: "original_profit_bound"`. That policy sets
the penalty to the sum of original profits plus 1, independent of the
variable order in the LP.

MKP with several binding bin capacities needs its own benchmark. An item
weighing 4 fits in a bin of capacity 6 and fits in neither of two bins of
capacity 3, even though the total capacity remains 6.

For the shared example, the optimal solution takes the first two items,
with weight 8 and profit 28. At depth 1, both QCE encodings yield a
feasibility probability of about 0.961389 and an optimum probability
of about 0.088045. MCKP uses six take-or-skip variables, and single-bin
MKP uses three assignment variables. Both simulate eight decision states.
[Example results](../../results/knapsack-converted-example/results.csv) ·
[Results and inputs for each model](../../results/knapsack-converted-example/results.json).

## Input

Use the [existing example](../Heuvel/example.json) directly.

```json
{
  "weights": [4, 4, 3],
  "values": [15, 13, 5],
  "capacity": 10
}
```

`weights[i]` and `values[i]` give the weight and profit of the same item.
The lists must have the same positive length and contain nonnegative
integers. `capacity` is a nonnegative integer. Add `"id": "toy-3"`
to name an instance. The runner uses the file stem when `id` is absent.
Each instance in a run needs a unique name. A JSON file may contain an
array of instances, each with its own `id`.

| Method | Input conversion for the original runner |
|---|---|
| `heuvel` | Retain weights, profits, and capacity. Build a full-slack, reduced-slack, or slackless QUBO. The method assumes positive integers, items each lighter than the capacity, and total weight above capacity. The full-slack demo has a 20-bit limit. |
| `bucher_pra` | Create a FastQAOA knapsack object and check the capacity using an indicator function. |
| `bucher_qce` | Write a temporary LP with two take-or-skip bits per item, an exactly-one constraint for each pair, and a shared capacity inequality. The standalone LP runner also accepts the group and budget models from the QCE paper. |

## Run configuration

The [example configuration](example_config.json) has a `runs` array.
Each entry supplies `method` and may include `options` and `id`. Use
different IDs when running several configurations for the same method,
such as `qce-p1-s2026` and `qce-p1-s2027`.

| Method | Options |
|---|---|
| `heuvel` | `depth`. Omit `slackless_target` to draw a target weight uniformly from the paper's interval on each attempt. Set `slackless_target` to use a fixed weight. |
| `bucher_pra` | `depth`, `qpe_ancillae`, `shift`, `maxiter`. The exact indicator always has a result row. The `qpe_ancillae` list contains distinct integers from 1 to 16. An empty list runs the exact indicator only. |
| `bucher_qce` | `depth`, `seed`, `maxiter`, `encoding` (`mckp` or `mkp_single_bin`), `penalty_policy`, `rho`, and `eta`. The `native` policy uses the demo defaults. When `eta` is omitted, the angle-fitting score also uses `rho`. The simulator caps the search space at 262,144 states. |
| `mohseni` | `depth`, `grid`, and `steepness` for the Copula-QAOA demo. |
| `christiansen` | `depth`, `bias`, `grid`, `eval_budget`, `restarts`, `seed`, `max_states`, and `uniform_feasible` for the QTG+AAM-QAOA demo. |
| `pawlewicz` | An empty configuration runs the exact MCKP solver. |
| `krajniak` | `seed`, `k`, `alpha`, `n_iter`, and `time_limit_s`. Results include HLD and HiGHS. |

Depth 0 scores the initialization. Angle schedules and optimization costs
can differ at the same depth. The `parameters` and `details` fields record
the parameters used, optimized angles when available, and encoding details.

## Output

| Field | Meaning |
|---|---|
| `p_feasible` | Probability that a started attempt yields a solution satisfying the original capacity. |
| `p_opt_per_attempt` | Probability that a started attempt yields a feasible solution attaining the exact optimum. |
| `p90_per_attempt` | Probability that a started attempt yields a feasible solution attaining at least 90% of optimal profit. |
| `expected_feasible_value_per_attempt` | Expected original profit over all started attempts, with zero profit assigned to infeasible or discarded outcomes. |
| `expected_value_ratio_per_attempt`, `expected_value_ratio_given_feasible` | Expected profit divided by the optimum, over all attempts or conditional on feasibility, respectively. A zero denominator leaves the ratio empty. |
| `p_retained` | Probability that postselection retains an attempt. Rows without postselection use 1. |
| `p_feasible_given_retained`, `p_opt_given_retained` | Probabilities conditional on retention. Both fields are `null` when retention has zero probability. |
| `optimal_value` | Reference optimum computed by dynamic programming over the original weights and profits. The shared example has optimum 28. |

Probabilities use a **0–1** scale. A per-attempt probability is
`p_retained` times the corresponding conditional probability. Discarded
attempts contribute zero. For Heuvel's slackless formulation,
`parameters.target_policy` records `uniform` or `fixed`, and
`details.targets` records the selection probability and the two outcome
probabilities for each target. The `uniform` policy averages over integer
weights from `capacity − max(weights) + 1` to `capacity`, with one target
draw per started attempt.

- `results.csv` contains one row per variant, keyed by `instance_id`,
  `run_id`, and `variant`. The final two columns contain JSON for parameters
  and details.
- `results.json` contains the format version, original instances, requested
  configuration, and every result row.

From version 2, `solver_type` distinguishes `classical` from
`quantum_simulation`. The `encoding` field records the model passed to
the runner. HLD, HiGHS, and Pawlewicz return a single solution. It is
scored using the decoded bits in `details.original_selection`, with
`objective_value`, `total_weight`, `is_feasible`, `is_optimal`,
`gap_pct`, and `solve_seconds`. An overweight solution has
`is_feasible=false` and an empty gap. Probability columns are empty for
single-solution solvers. Classical solve times measure CPU calls.

## Comparison at a common number of attempts

`p=0` measures initialization, and `p=1` measures the first layer of each
method. Evaluate both on the same input, then compare against uniform
sampling over all original bitstrings and uniform sampling over the
feasible subset. Uniform feasible sampling gives a distribution reference.
Generating a feasible draw has its own cost.

In the reference configuration, PRA uses the exact optimum to scale
the phase, and QTG constructs the feasible state space on the CPU.
These operations precede sampling and fall outside the angle-evaluation
count.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m implement.knapsack_benchmark \
  --instance implement/Heuvel/example.json \
  --config implement/knapsack_benchmark/comparison_config.json \
  --evaluation-attempts 1 4 16 64 \
  --output-dir results/knapsack-same-attempts
```

`sampling.csv` estimates the probability of seeing at least one optimum
in $S$ independent attempts after fixing the angles as $1-(1-P_*)^S$,
where $P_*$ is `p_opt_per_attempt`. The calculation uses the simulated
distribution. Postselection discards still count toward $S$. For Heuvel's
uniform target policy, the formula assumes an independent target draw at
each attempt.

| Method | Angle selection and `training_evaluations` count |
|---|---|
| Heuvel | Fixed linear schedule with zero angle evaluations. For slackless QUBO, `details.targets` records the number of target weights separately. |
| Bucher PRA | Counts L-BFGS objective calls across optimized layers. Finite-QPE rows reuse the exact IF angles. |
| Bucher QCE | Counts BFGS `nfev` at each depth. Objective and gradient share a callback, so `njev` would duplicate those calls. |
| Mohseni | Two-angle grid search with `depth × grid²` evaluations per mixer. |
| Christiansen | Counts grid points and Powell evaluations, including any configured restarts. |

Sum angle evaluations once per `instance_id`, `run_id`, and
`training_group` because PRA rows can share a fit.
`worker_wall_seconds` measures elapsed CPU-host time for a complete worker
call, including startup, imports, conversion, and the return of results.
The value repeats for rows from a single call. `solve_seconds` measures
only the classical solver call.

This experiment matches final attempt counts and retains each demo's
angle optimizer. Isolating the circuit effect at a fixed fitting cost
requires a common training objective, evaluation budget, and stopping
rule. A single statevector evaluation can still have different costs
across circuits. The CSV reports evaluation counts, probabilities, and
CPU times separately.

The pilot uses three instances with 3, 6, and 10 items. Reproduce it
using the three `knapsack_01.json` files under
`results/knapsack-comparison-example/inputs/` and the same configuration
and sampling schedule.
[Per-attempt results](../../results/knapsack-comparison-example/results.csv) ·
[Results by sampling budget](../../results/knapsack-comparison-example/sampling.csv).

## Environment

The shared runner uses an existing virtual environment for each method
when it finds one. For a fresh clone, set up the two environments using
the [Bucher PRA](../BucherPRA/README.md) and [Bucher QCE](../BucherQCE/README.md)
guides. Heuvel uses its own environment, the QCE environment, or the
current Python with NumPy installed.

The seven-method configuration also uses the [Krajniak](../Krajniak/README.md)
upstream environment. Set it up with `bash implement/Krajniak/setup.sh`.
Mohseni and Christiansen can use the QCE environment with NumPy and SciPy.
The original demos' size limits apply to the shared inputs.
