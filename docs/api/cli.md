# Allocation command-line runners

Sources: [annealer](../../scripts/solve_allocation.py),
[classical baselines](../../scripts/run_baselines.py).
Related: [input/model](selective-mckp.md), [QUBO](qubo.md), [baselines](baselines.md).
Both scripts use Selective-MCKP JSON only; RAM format detection and execution
have been removed. Extra top-level metadata follows the loader's ignored-field
policy, including keys that used to trigger mixed-format detection.

## Simulated annealing

```bash
uv run --locked python scripts/solve_allocation.py data/selective_mckp_4x2.json
```

The only argument is the dataset path (relative paths use the launch directory).
`main() -> None` uses argparse, the validated loader, and the weighted exactly-one
builder. Schema/JSON errors exit 2 with an argparse diagnostic and no allocation;
filesystem errors propagate. The script locates its own `src` directory.

The runner passes penalty `1 + sum(original profits)` and runs the existing
annealer with reads=256, sweeps=2000, seed=7. It decodes through the converter and
checks original constraints. No baseline solver is invoked by this command.

Output includes path, method, N/M/B, allocation/QUBO variable counts, penalty,
energy, feasibility, every selected model option and its original profit/cost,
and raw totals. Option 0 means skip; JSON option j maps to j+1. No or multiple
active choices are flagged; an infeasible allocation retains its actual totals
and is explicitly labeled. No repair, retry or optimality assertion is applied.
A completed infeasible annealing run still exits 0. The sample has 12 allocation
bits, 16 current-converter QUBO bits, and penalty60.

## Classical baselines

```bash
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json --method hld --partitions 2 --batch-jobs 2 --json
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json --output results/sample-baselines.json
```

`main(argv: list[str] | None = None) -> int` returns the exit status; direct
execution exits with it. The script has no installed console entry point.

| Argument | Default / meaning |
| --- | --- |
| `dataset` | Required saved JSON path |
| `--method` | `compare`; alternatively `highs`, `partition_optimal`, `hld` |
| `--partitions` | 2; positive integer, effective K=min(requested,N) |
| `--hld-iterations` | 20; positive integer |
| `--hld-alpha` | .9; finite numeric in [0,1] |
| `--hld-lambda-max` | None; derived bound, or finite positive override used unchanged |
| `--time-limit` | 60; finite positive seconds **per method** |
| `--solver-seed` | 7; integer in [0,2**31-2], separate from instance seed |
| `--batch-jobs` | 1; positive integer, capped at effective K |
| `--json` | Emit one JSON report on stdout instead of human text |
| `--output` | Optional JSON destination; relative to launch directory |
| `--overwrite` | Replace an existing report; requires `--output` |

Compare runs HiGHS, partition-optimal, and raw HLD in that order. Native threads
are fixed to one, presolve on, both MIP gaps zero. Defaults are project settings,
not the paper's tuned experiment configuration. Runs work offline after install.
See [baselines](baselines.md) for algorithms, result semantics and formulas.

Human output includes status, profit, cost/budget, gap, method wall time,
certificate/heuristic/fallback labels, choices, settings, and HLD gain. JSON
contains schema_version1, input absolute path/byte SHA-256 and generation metadata,
requested/effective configuration, results/metrics, and CLI timing. Diagnostics
go to stderr; native logging is disabled. Report-preparation/end-to-end timing
ends at report finalization, before JSON serialization/publication/stdout I/O.
Method wall times include validation, construction, native work and postprocessing.

Output parent directories are created. Existing paths (including dangling links)
are protected unless overwrite is requested; input/provenance aliases are always
rejected. A complete temporary report is staged beside the destination and
published by exclusive link or atomic replacement. Caught failures preserve prior
output and clean staging files. No concurrent-writer or crash-durability guarantee.

| Exit | Meaning |
| --- | --- |
| 0 | Completed validated run, including honest timeout/unavailable reference |
| 2 | Invalid arguments/schema/config or output conflict |
| 1 | Filesystem, backend, result validation or publication failure |

Runtime error results can be reported as JSON with null allocations/totals.
Invalid inputs produce no allocation report. No command generates instances,
adds RAM compatibility, performs a sweep, or runs QAOA.
