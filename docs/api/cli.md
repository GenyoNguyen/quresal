# Allocation command-line runners

Sources: [standalone allocator](../../scripts/solve_allocation.py),
[comparison runner](../../scripts/run_baselines.py). Related:
[input/model](selective-mckp.md), [QUBO](qubo.md), [baselines](baselines.md).
Both scripts accept saved Selective-MCKP JSON only and work offline after install.
Extra metadata follows the loader's ignored-field policy. There is no RAM dispatch,
instance generation, experiment sweep, Ising execution, or QAOA in these commands.

## Standalone simulated annealing

```bash
uv run --locked python scripts/solve_allocation.py data/selective_mckp_4x2.json
uv run --locked python scripts/solve_allocation.py data/selective_mckp_4x2.json --reads 128 --sweeps 1000 --solver-seed 9 --time-limit 5
uv run --locked python scripts/solve_allocation.py --help
```

`main(argv=None) -> int` loads and validates input, calls the shared
`solve_baseline(data, "qubo", config=...)`, and renders detailed human output.
Direct execution exits with the return value. The script locates its own `src`
directory; dataset paths resolve relative to the launch directory.

| Argument | Default / meaning |
| --- | --- |
| `dataset` | Required saved JSON path |
| `--reads` | 256; positive integer independent annealing reads |
| `--sweeps` | 2000; nonnegative integer; one proposed flip per read per step; zero evaluates initial states only |
| `--solver-seed` | 7; integer in [0,2**31-2], separate from generation seed |
| `--time-limit` | 60; finite positive seconds for the whole method, cooperative |

Both runners use the QUBO API's fixed penalty **20.0**, replacing the standalone
script's former `1 + sum(profits)` policy. No penalty flag, repair, retry,
feasible-sample filter, or quality guarantee is provided. This can return
infeasible allocations even when the penalized QUBO is globally minimized.
No reference solver is automatically invoked by the standalone command.

Output includes path, method/status, N/M/B, allocation/QUBO bit counts, fixed
penalty, settings/completed sweeps, energy, method/stage times, feasibility, and
actual selected options with original costs/profits. Option 0 is skip; JSON option
j maps to j+1. Empty/multiple choices are flagged and raw totals are retained and
labeled when infeasible. The sample has 12 allocation and 16 current-mapper QUBO
bits. A timeout without a candidate explicitly reports its absence and prints no
invented group choices or raw totals. There is no standalone JSON/output mode.

## Comparison runner

```bash
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json --method qubo --qubo-reads 128 --qubo-sweeps 1000 --json
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json --method hld --partitions 2 --batch-jobs 2
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json --output results/sample-baselines.json
uv run --locked python scripts/run_baselines.py --help
```

`main(argv=None) -> int` returns the exit status. All arguments have descriptions
and applicable defaults in `--help`; help does not execute solvers.

| Argument | Default / meaning |
| --- | --- |
| `dataset` | Required saved JSON path |
| `--method` | `compare`; alternatively `highs`, `partition_optimal`, `hld`, `qubo` |
| `--partitions` | 2; positive integer for decomposition, effective K=min(requested,N) |
| `--hld-iterations` | 20; positive HLD price-search iterations |
| `--hld-alpha` | .9; finite weight in [0,1], mixing equal shares and estimated demand |
| `--hld-lambda-max` | None; derived price bound, or finite positive override used unchanged |
| `--time-limit` | 60; finite positive seconds **per method**, including validation/build/solve/postprocessing |
| `--solver-seed` | 7; integer in [0,2**31-2], separate from instance seed; also annealing seed |
| `--batch-jobs` | 1; positive decomposition workers, capped at effective K; native threads stay 1 |
| `--qubo-reads` | 256; positive independent annealing reads |
| `--qubo-sweeps` | 2000; nonnegative annealing steps, one proposed flip per read; zero supported |
| `--json` | Emit JSON on stdout instead of human text |
| `--output` | Optional JSON destination; relative to launch directory |
| `--overwrite` | Replace an existing report; requires `--output` |

Default order is HiGHS, partition-optimal, raw HLD, then QUBO simulated annealing.
Each receives the same coefficients/budget and its own time limit. Native MILP
settings remain one thread, presolve on and zero MIP gaps. QUBO deadlines are
checked between construction stages and annealing sweeps; in-flight work may
overrun. Defaults are project settings, not the paper's tuned configuration.

Human output includes status, valid profit/cost/gap, method time, certificate or
heuristic labels, choices, settings, and HLD gain. QUBO adds backend, energy,
bit counts, feasibility, and raw choices/totals; unavailable valid values are
labeled. Only certified full-instance HiGHS supplies exact gaps. Raw infeasible
profit is never treated as a valid candidate objective.

## JSON compatibility, persistence and exits

Comparison reports now emit **`schema_version=2` for all methods**. Version 1
had three methods and no QUBO infeasible/empty-timeout variants. Existing keys
remain, with appended QUBO configuration and method-specific metadata. External
consumers must accept version 2 and its expanded status/result contract; there
is no version-1 output option or in-repository report reader to migrate.

JSON includes absolute input path, byte SHA-256 and generation metadata,
requested/effective settings, results/metrics, and CLI timings. For infeasible
QUBO candidates, valid `choices`, `profit`, `total_cost` are null while
`metadata.qubo` preserves raw bits, selections and integer totals. A timeout
can have a feasible candidate, an infeasible candidate, or no candidate. See the
[baseline contract](baselines.md) for complete semantics.

Diagnostics go to stderr; native logs are disabled. CLI report/end-to-end times
end before serialization, publication and stdout I/O. Method times include all
method stages and final validation. Source datasets/provenance are never modified.

Output directories are created. Existing paths, including dangling links, require
`--overwrite`; dataset/provenance aliases remain protected. A complete temporary
report is staged beside the destination and published by exclusive link or atomic
replacement. Caught failures preserve prior output and remove staging files.
There is no concurrent-writer or crash-durability guarantee.

| Exit | Meaning |
| --- | --- |
| 0 | Completed feasible/infeasible run or honest timeout/unavailable reference |
| 2 | Invalid arguments/schema/config or output conflict |
| 1 | Filesystem, backend, validation, reporting or publication failure |

Invalid inputs produce no allocation report. Execution errors can be represented
as results with null valid allocations/totals; the command then exits 1. Neither
script has an installed console entry point.
