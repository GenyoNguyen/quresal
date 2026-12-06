# Current API reference

These pages describe implemented interfaces. [PROBLEM_STATEMENT.md](../../PROBLEM_STATEMENT.md)
defines the Selective-MCKP research target; [spec 005](../specs/005-replace-annealing-with-qaoa.md)
records QAOA implementation and acceptance evidence.

| Concern | Reference | Module |
| --- | --- | --- |
| Upstream data, weighted alternatives, explicit skips | [Selective-MCKP](selective-mckp.md) | quresal.selective_mckp |
| Sufficient-penalty QUBO conversion and decoding | [QUBO](qubo.md) | quresal.qubo |
| Normalized full-matrix Hamiltonian conversion | [Ising](ising.md) | quresal.ising |
| Noisy local FakeKingston QAOA | [QAOA](qaoa.md) | quresal.qaoa |
| HiGHS, partition-optimal, HLD and QAOA comparisons | [Baselines](baselines.md) | quresal.baselines |
| Saved-input runners and reports | [CLI](cli.md) | scripts |
| Generation, provenance and offline cache | [Generation](generation.md) | generator |

Import from these modules; there are no package-root re-exports or installed
CLI entry points. Annealing and RAM compatibility are removed.

Both runners share sufficient penalties, Ising conversion, generic quantum
execution and allocation accounting. QAOA uses GPU Aer by default or explicit
CPU, with pinned offline
FakeKingston connectivity/native gates/noise. Samples retain original integer
totals and unfiltered feasibility/success denominators. No repair, fabricated
quantum fallback, hardware job or QAOA certificate exists. Only certified
full-instance HiGHS supplies exact references.

Reports have no schema-version field or compatibility mode. Historical
[spec 004](../specs/004-integrate-qubo-comparisons.md) records the retired
fixed-penalty annealing behavior; it is not the current contract.

Tiny exhaustive energies/minima, analytical ideal circuits, controlled population/
deadline tests and real noisy smoke runs provide bounded evidence. They do not
establish universal floating-point equivalence, heuristic quality guarantees,
paper-scale replication or quantum advantage. Required checks, the completed
resource run and user acceptance are recorded in spec 005.

[Spec 006](../specs/006-optimize-qaoa-simulation.md) records GPU setup,
configurable execution, strict hardware integration and bounded performance
acceptance. Both CLIs expose the shared execution controls. GPU availability
errors never silently choose CPU; CPU-only callers select it explicitly.
