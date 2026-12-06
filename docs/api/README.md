# Current API reference

These pages document implemented behavior; [PROBLEM_STATEMENT.md](../../PROBLEM_STATEMENT.md)
defines the research target. Selective-MCKP is the only supported allocation model.
RAM fixtures, `quresal.model`, and RAM CLI dispatch have been removed.

Read the problem statement, this index, and corresponding source/tests before
planning a change. Keep future contracts in specs until implemented.

| Concern | Reference | Source |
| --- | --- | --- |
| Input schema, weighted configurations, explicit skips | [Selective-MCKP](selective-mckp.md) | [selective_mckp.py](../../src/quresal/selective_mckp.py) |
| QUBO, penalties, annealing, decoding | [QUBO](qubo.md) | [qubo.py](../../src/quresal/qubo.py) |
| Exact HiGHS, partition-optimal, HLD, results and comparisons | [Baselines](baselines.md) | [baselines.py](../../src/quresal/baselines.py) |
| Running saved datasets and producing reports | [CLI](cli.md) | [annealer](../../scripts/solve_allocation.py), [baselines](../../scripts/run_baselines.py) |
| Generator settings, provenance, cache and offline reuse | [Generation](generation.md) | [generate_dataset.py](../../scripts/generate_dataset.py) |

Import from `quresal.selective_mckp`, `quresal.qubo`, or `quresal.baselines`.
The package initializer has no re-exports and there are no installed CLI entry points.

## Implemented boundary and evidence

The loader validates upstream `[profit,cost]` tables. The model adds an explicit
zero choice per group, preserving the selective problem. The annealing runner
reports actual choices/totals and feasibility without repair or quality claims.

The baseline runner solves the original constrained problem directly, records
source/configuration/runtime information and independently checks integer totals.
Only a certified full-instance HiGHS result supplies an exact reference. HLD and
partition-optimal remain heuristics, including when their profits match the
reference. Timeouts, unavailable certificates, and skip fallbacks are explicit.

Tests cover schema/provenance, tiny-model enumeration, QUBO round trip, generation,
CLI reporting/publication, native incumbent validation, exact enumeration,
decomposition phases/zero caps, deadlines/parallel mapping, and metric arithmetic.
See [spec 003](../specs/003-classical-baseline-algorithms.md) for observed TDD,
integration and gate evidence; [spec 002](../specs/002-configurable-dataset-generation.md)
records generator work. Historical specs retain retired API paths as evidence.

Full QUBO energy-equivalence certification, Ising execution and QAOA remain
unimplemented. Installed Qiskit libraries do not establish those capabilities.
Tiny correctness checks do not reproduce paper-scale performance experiments.

Update affected API pages with changes to schema, signatures, defaults, validation,
solver semantics, reporting, and tested guarantees.
