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
| Exact HiGHS, partition-optimal, HLD, QUBO results and comparisons | [Baselines](baselines.md) | [baselines.py](../../src/quresal/baselines.py) |
| Running saved datasets and producing reports | [CLI](cli.md) | [annealer](../../scripts/solve_allocation.py), [baselines](../../scripts/run_baselines.py) |
| Generator settings, provenance, cache and offline reuse | [Generation](generation.md) | [generate_dataset.py](../../scripts/generate_dataset.py) |

Import from `quresal.selective_mckp`, `quresal.qubo`, or `quresal.baselines`.
The package initializer has no re-exports and there are no installed CLI entry points.

## Implemented boundary and evidence

The loader validates upstream `[profit,cost]` tables. The model adds an explicit
zero choice per group, preserving the selective problem. The annealing runner
reports actual choices/totals and feasibility without repair or quality claims.

The comparison runner executes HiGHS, partition-optimal and HLD on the original
constrained problem, then QUBO simulated annealing on the equivalent allocation
model. It independently checks integer totals and records method-specific source,
configuration and stage timings. Both CLIs share fixed-penalty-20 QUBO solving
and preserve raw infeasible candidates without repair.
Only a certified full-instance HiGHS result supplies an exact reference. HLD and
partition-optimal remain heuristics, including when their profits match the
reference. Timeouts, unavailable certificates, and classical skip fallbacks are
explicit. QUBO never supplies a certificate or fabricated fallback; invalid
candidates have null valid objectives/gaps and retain actual raw diagnostics.

Tests cover schema/provenance, tiny-model enumeration, QUBO round trip, generation,
bounded QUBO energy/minimum checks, fixed-penalty counterexamples,
CLI reporting/help/publication, native incumbent validation, exact enumeration,
decomposition phases/zero caps, deadlines/parallel mapping, and metric arithmetic.
See [spec 003](../specs/003-classical-baseline-algorithms.md) for observed TDD,
integration and gate evidence; [spec 002](../specs/002-configurable-dataset-generation.md)
records generator work. [Spec 004](../specs/004-integrate-qubo-comparisons.md)
records shared QUBO solving, cooperative deadlines and version2 reports.
Historical specs retain retired API paths as evidence.

Bounded exact checks do not establish universal QUBO numerical correctness or
fixed-penalty equivalence. Ising execution and QAOA remain unimplemented.
Installed Qiskit libraries do not establish those capabilities.
Tiny correctness checks do not reproduce paper-scale performance experiments.

Update affected API pages with changes to schema, signatures, defaults, validation,
solver semantics, reporting, and tested guarantees.
