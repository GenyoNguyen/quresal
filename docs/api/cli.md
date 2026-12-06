# Allocation command-line runners

Sources: [standalone](../../scripts/solve_allocation.py) and
[comparison](../../scripts/run_baselines.py). Both consume saved Selective-MCKP
JSON and work offline after installation.

```bash
uv run --locked python scripts/solve_allocation.py data/selective_mckp_4x2.json
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json --method qaoa --qaoa-depth 1 --qaoa-iterations 1 --qaoa-shots 8 --qaoa-final-shots 8 --json
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json --method hld --partitions 2 --batch-jobs 2
```

## Shared quantum controls

| Argument | Default / meaning |
| --- | --- |
| dataset | Required saved JSON path, relative to launch directory |
| --qaoa-depth | 1; positive number of layers |
| --qaoa-iterations | 25; positive SPSA iterations |
| --qaoa-shots | 128; positive shots per objective evaluation |
| --qaoa-final-shots | 1024; positive shots in separate final population |
| --qaoa-simulator-device | GPU; CPU is explicit, no fallback |
| --qaoa-optimization-level | 2; integer 0–3, exact synthesis |
| --qaoa-threads | 2; positive Aer thread limit |
| --qaoa-parallel-shots | Omitted profile cap <= threads; explicit positive int <= threads |
| --qaoa-fusion-max-qubit | 3; integer 2–5 |
| --[no-]qaoa-shot-branching | Enabled; share noisy trajectory states |
| --[no-]qaoa-shot-branching-sampling | Enabled; requires branching |
| --[no-]qaoa-gpu-batched-shots | Omitted profile setting on GPU, disabled on CPU; explicit enable requires GPU and branching off |
| --solver-seed | 7; integer [0,2**31-2], distinct from generation seed |
| --time-limit | Omitted: native methods 60 seconds each, QAOA 300. Explicit value overrides every selected method's own cooperative limit. |

Both runners use the same allocation adapter and automatic sufficient penalty.
Quantum execution is local GPU Aer by default, or explicit CPU, with packaged FakeKingston noise, native gates
and connectivity. Defaults cap routed active qubits at 20, Aer memory at 2048 MiB
and threads at two. Other advanced settings/explicit angles are Python-only.
To disable branching, also disable terminal sampling with
`--no-qaoa-shot-branching-sampling`. GPU batching requires both disabled.
GPU capability/runtime failures exit 1 and never silently select CPU or ideal
execution. Invalid flag combinations exit 2 before solver submission.
There is no penalty flag, repair or optimality guarantee. In-flight backend jobs
may overrun a deadline; actual work/time and partial populations are labeled.

Output includes chosen/raw options, original totals, status/feasibility/rates,
source population, energy, settings, logical/active simulation widths and timing.
Option 0 is skip. No-candidate timeouts print no invented allocation. The
standalone interface remains text-only and does not invoke a reference solver.

## Comparisons

`--method` defaults to `compare`; alternatives are `highs`,
`partition_optimal`, `hld` and `qaoa`. Default order is those four methods,
on identical coefficients/budget, each with its own limit. Only certified
full-instance HiGHS supplies exact gaps and sample success references.

Existing native controls remain:

| Argument | Default / meaning |
| --- | --- |
| --partitions | 2; positive, effective min(value,N) |
| --hld-iterations | 20; positive price-search iterations |
| --hld-alpha | .9; finite mixing weight [0,1] |
| --hld-lambda-max | None; derived bracket, or finite positive override |
| --batch-jobs | 1; positive decomposition workers, capped at partition count |
| --json | Emit finite JSON rather than human output |
| --output | Optional JSON destination |
| --overwrite | Replace an existing output; requires --output |

JSON has no `schema_version`. No older report/output format, method alias,
annealing flag or compatibility dispatcher is supported. Dataset metadata and
exact input-byte hash, requested/effective settings, results, metrics and timings
remain. `metadata.qaoa` adds reported counts, candidate/raw diagnostics and quantum
history; see [baselines](baselines.md) and [QAOA](qaoa.md).

## Performance benchmark

```bash
uv run --locked python scripts/benchmark_qaoa.py data/selective_mckp_4x2.json --output benchmark.json
```

The output must be new and the input must match the saved sample's hash. The
fixed 30-minute budget includes all timed probes/full calls and their setup;
dependency installation/access readiness precede it. Screening takes at most
eight minutes. Reports retain failed/terminated trials, actual GPU diagnostics,
complete work/timings and three paired seed-7/11/19 CPU/GPU calls. Exit 0 means
the strict GPU performance criteria passed; exit 1 means they did not. See
[QAOA](qaoa.md) for the criteria and strict GPU integration command.

## Persistence and exits

Reports stage complete bytes beside the destination, then publish exclusively
or replace atomically when requested. Existing paths/dangling symlinks require
overwrite; dataset/provenance aliases are protected. Caught failures preserve
prior output and clean staging files. There is no concurrent-writer or
crash-durability guarantee. Source inputs/provenance are not changed.

| Exit | Meaning |
| --- | --- |
| 0 | Completed feasible/infeasible result or truthful timeout |
| 2 | Invalid arguments/input/configuration or output conflict |
| 1 | Filesystem/backend/validation/reporting/publication failure |

Diagnostics go to stderr; invalid inputs produce no allocation report.
CLI timing ends before serialization/publication/stdout; method timing includes
final validation. `--help` explains controls without running a solver.
