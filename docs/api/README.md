# Current API reference

These pages describe the implementation in `src/quresal` and
the scripts in `scripts/`. Read them as the current behavior, and read
[PROBLEM_STATEMENT.md](../../PROBLEM_STATEMENT.md) as the target research
problem. The current workflow covers configurable generation, Selective-MCKP
loading, and classical annealing alongside the legacy RAM model; the quantum
research stages remain planned.

## Required context before drafting a spec

Always read [PROBLEM_STATEMENT.md](../../PROBLEM_STATEMENT.md), this index,
and the corresponding reference pages below. Follow their source links to
check the affected implementation and tests. If a change spans layers, read
every affected page. Record the relevant pages and any gap between current
behavior and the target problem in the spec.

| Change concerns | Required API reference | Implementation |
| --- | --- | --- |
| JSON inputs, workloads, allocation data, variables, objectives, constraints | [Data and allocation model](model.md) | [model.py](../../src/quresal/model.py) |
| Upstream Selective-MCKP inputs, weighted choices, skip options | [Selective-MCKP model](selective-mckp.md) | [selective_mckp.py](../../src/quresal/selective_mckp.py) |
| QUBO coefficients, penalties, annealing, result decoding | [QUBO and solver](qubo.md) | [qubo.py](../../src/quresal/qubo.py) |
| Command arguments, printed results, running examples | [Command-line runner](cli.md) | [solve_allocation.py](../../scripts/solve_allocation.py) |
| Dataset generation, provenance, cache setup and reuse | [Generation](generation.md) | [generate_dataset.py](../../scripts/generate_dataset.py) |
| Regression expectations or verification coverage | Relevant pages above and the test coverage below | [test_qubo.py](../../tests/test_qubo.py) |

The package [initializer](../../src/quresal/__init__.py) contains only a
docstring; import public objects from `quresal.model`, `quresal.selective_mckp`,
or `quresal.qubo`.
There are no package-level re-exports or installed CLI entry points.

## Implementation boundary

The legacy RAM example reserves each workload's
minimum RAM, then select independent optional 1 GB increments to maximize
their summed utilities within the remaining shared capacity. The code
builds a constrained binary model, converts it with Qiskit's optimization
mapper, and runs a NumPy simulated annealer. The CLI also solves the
constrained RAM model with `ScipyMilpSolver`.

The Selective-MCKP path loads upstream JSON, adds an explicit skip per group,
builds weighted mutually exclusive choices in generic resource units, and
uses the same converter/annealer. A saved 4×2 sample and its upstream
generation recipe/provenance are included. The CLI reports actual selections,
raw totals and feasibility without repairing invalid results or claiming
optimality. This branch does not run a classical reference comparison.

A separate standard-library generation launcher retrieves verified pinned upstream
sources, caches an isolated runtime, and writes one configurable dataset and
provenance pair. A valid cache supports offline generation without uv. See
[generation](generation.md); the solver CLI itself does not generate data.

HLD, an exact HiGHS experiment interface, full QUBO equivalence validation,
Ising mapping, and QAOA remain unimplemented. Installed quantum dependencies
do not establish those capabilities.

## Existing examples and tests

| Fixture | Minimum RAM | Additional capacity | Allocation bits | QUBO bits with current converter | Expected optimal utility |
| --- | --- | --- | --- | --- | --- |
| [3 × 3](../../data/ram_allocation_3x3.json) | 6 GB | 5 GB | 9 | 12 | 46 |
| [5 × 5](../../data/ram_allocation_5x5.json) | 10 GB | 5 GB | 25 | 28 | 58 |

QUBO counts include converter-generated slack bits; they are distinct from
the original allocation-bit counts asserted by the tests.

[test_qubo.py](../../tests/test_qubo.py) has two tests, each parameterized
over both fixtures (four cases):

- `test_datasets_have_expected_classical_optima` checks the original
  variable count and SciPy MILP objective against the table above.
- `test_qubo_solution_is_feasible_and_optimal` uses the default QUBO
  penalty and annealing settings, decodes the result, and checks constrained
  feasibility and the expected utility.

Those four tests establish legacy regression results for two fixtures and the
default seed. They do not establish a global-optimum guarantee for the annealer.

[test_selective_mckp.py](../../tests/test_selective_mckp.py) adds loader/schema
checks, sample provenance/checksum checks, independent tiny-model enumeration,
skip feasibility, sample variable counts, and a real QUBO round trip.
[test_cli.py](../../tests/test_cli.py) checks both formats through subprocess
runs, controlled feasible/infeasible selections and totals, and invalid/mixed
schema errors. New-format tests do not require annealing feasibility or
optimality. No tests establish exhaustive QUBO energy equivalence,
multiple-seed performance, or intermediate annealing behavior.

[test_generate_dataset.py](../../tests/test_generate_dataset.py) covers offline
generation orchestration, worker execution with controlled imports, provenance,
cache behavior, and publication recovery. Separate real cold/warm and custom
generation evidence is recorded in [spec 002](../specs/002-configurable-dataset-generation.md).

## Keeping these pages current

When an implementation change affects signatures, defaults, data formats,
variable ordering, validation, solver behavior, CLI output, or tested
guarantees, update the affected reference pages in the same change. Keep
planned behavior in the problem statement or feature spec until it is
implemented. Documentation should describe observed code behavior and
explicit limitations, rather than infer guarantees from function names.
