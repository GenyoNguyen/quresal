# Command-line runner

Source: [scripts/solve_allocation.py](../../scripts/solve_allocation.py).
Related references: [legacy RAM input](model.md), [Selective-MCKP input](selective-mckp.md),
[QUBO defaults and limitations](qubo.md), [API index](README.md).

## Invocation and arguments

After installing dependencies with `uv sync --locked`, run from the repository root:

```bash
uv run --locked python scripts/solve_allocation.py data/selective_mckp_4x2.json
uv run --locked python scripts/solve_allocation.py data/ram_allocation_3x3.json
uv run --locked python scripts/solve_allocation.py data/ram_allocation_5x5.json
```

```text
usage: solve_allocation.py [-h] dataset
```

`dataset` is the single required positional argument. `argparse` converts
it to `pathlib.Path`; relative dataset paths are resolved against the
process's working directory. `-h` / `--help` displays argument help. The
script prepends the repository's `src` directory to `sys.path` using its
own location, but does not change the working directory. There is no
installed console-script entry point in [pyproject.toml](../../pyproject.toml).

The only public runner function is:

```python
main() -> None
```

It reads arguments from the process command line and prints results to
standard output; it does not accept an explicit argument list or return a
structured result. Running the script directly invokes `main()`.

## Format selection

The root must be a JSON object. Presence of any `N`, `M`, `B`, or `items`
key selects the Selective-MCKP loader, even if the rest of that schema is
malformed. Mixing those keys with `workloads` is rejected as ambiguous.
Other objects use the legacy RAM loader. The saved sample needs no network
access; the command does not generate or download instances.

## Selective-MCKP execution and output

The command builds weighted exactly-one choices with synthetic option zero
for skipping, converts to QUBO with penalty `1 + sum(original profits)`, and
runs simulated annealing with `reads=256`, `sweeps=2000`, `seed=7`. Decoding
uses the converter; feasibility is checked against the constrained model.
No classical MILP/HLD reference is run for this branch.

Printed fields are `Dataset` (the supplied path), `Method: simulated annealing`,
`Groups`, `Original options per group`, `Budget`, `Allocation variables`,
`QUBO variables` (including auxiliaries), `Penalty`, `QUBO energy` (one decimal),
and `Feasible allocation`. The saved sample has budget 10, 12 decision bits,
16 QUBO bits with the current converter, and penalty 60.

Under `Allocation`, each group lists all selected model option indices and
their summed original cost/profit, followed by each selected option's individual
profit/cost pair. Option zero is synthetic; original JSON option `j` maps to
model option `j+1`. A sole zero is labeled `skipped`. Zero or multiple selected
choices are labeled `INVALID: expected exactly one choice`; actual selections
are retained. No arbitrary choice or repair is applied.

Finally, `Raw selected cost: used/B` and `Raw selected profit` report all active
choices. An infeasible result prints `INFEASIBLE: raw totals do not describe a
valid allocation`. A completed run exits successfully even if infeasible. No
result is labeled optimal, and feasibility/optimality are not guaranteed.

## Legacy RAM execution and output

The script loads the legacy RAM JSON, builds the constrained allocation
model, builds a QUBO using penalty `20.0`, and runs the annealer with
`reads=256`, `sweeps=2_000`, and `seed=7`. It decodes the bit vector and
checks constrained feasibility. It then independently solves the original
constrained model using `ScipyMilpSolver`.

Printed fields, in order, are:

1. `Dataset`: the JSON name.
2. `QUBO variables`: original allocation bits plus converter auxiliaries.
3. `QUBO energy`: the annealer's reported energy, to one decimal place.
4. `Feasible allocation`: the mapper's feasibility Boolean.
5. `Allocation`: each workload name in input order and its minimum RAM
   plus the number of selected increments, in GB.
6. `RAM used`: summed allocation versus total capacity, in GB.
7. `QUBO utility`: original-model objective evaluated on the decoded
   allocation, to one decimal place.
8. `Classical optimum`: `reference.fval` from `ScipyMilpSolver`, to one
   decimal place.

The reference solver's status is not inspected before printing
`Classical optimum`; the runner relies on its result. It also prints an
infeasible annealing allocation without retrying, repairing, or deliberately
exiting with an error status. Utility output alone is not a feasibility or
optimality certificate. For the checked-in fixtures, tests establish
feasible default-seed allocations with utilities `46` and `58`; see the
[coverage summary](README.md#existing-examples-and-tests).

## Error handling and scope

Argument errors and help use standard `argparse` behavior. Non-object roots,
mixed formats, and Selective-MCKP schema validation errors use `parser.error`
(stderr with a useful message, exit 2, no allocation report). File, JSON syntax,
legacy-loader, model-building, conversion, and solver errors propagate as
exceptions. There are no command options for penalty, seed, number of
reads, sweeps, solver selection, output file, JSON output, or experimental
metadata. The runner does not save results.

The command supports upstream Selective-MCKP and optional unit-cost RAM
increments. It does not generate instances, invoke HLD, expose an exact
HiGHS benchmark interface, map an Ising Hamiltonian, or run QAOA. Those are
target work described in
[PROBLEM_STATEMENT.md](../../PROBLEM_STATEMENT.md), not existing CLI features.
