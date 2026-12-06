# Classical Selective-MCKP baselines from the HLD paper

- Status: Accepted
- Spec ID: 003
- Approval: User explicitly requested “PLEASE IMPLEMENT THIS PLAN” with the
  complete S0–S7 implementation plan in chat on 2026-12-03.
- Acceptance: User stated “Accept the spec. Do the finishing works.” in chat
  on 2026-12-06.
- Clarification: Resolved; intent answered and remaining technical details
  explicitly delegated in chat on 2026-12-03.

## Goal

Run **HLD, exact HiGHS, and partition-optimal** on an existing Selective-MCKP
dataset through Python and a separate CLI. Return auditable allocations,
termination information, configuration, timings, and comparison metrics.
Remove the old RAM datasets and all RAM-model compatibility so Selective-MCKP
is the sole supported allocation model and input format.
Establish exact references for small future quantum experiments without
claiming that decomposition is globally optimal or reproducing the paper's
large-scale results.

## Context read before drafting

- [Problem statement](../../PROBLEM_STATEMENT.md), especially sections 2,
  3.1–3.2, and 4.1–4.4: pinned release, selective/exactly-one equivalence,
  selected classical baselines, metrics, and reduced experiment sizes.
- [API index](../api/README.md), [Selective-MCKP](../api/selective-mckp.md),
  `docs/api/model.md` (retired by S0), [QUBO](../api/qubo.md),
  [CLI](../api/cli.md), and [generation](../api/generation.md).
- [Workflow](../WORKFLOW.md), [template](TEMPLATE.md), and [agent instructions](../../AGENTS.md).
- `src/quresal/selective_mckp.py`: `SelectiveMckpData`,
  `load_selective_mckp_data`, `SelectiveMckpModel`,
  `build_selective_mckp_model`; `src/quresal/model.py`;
  `src/quresal/qubo.py`: `build_qubo`, `solve_qubo`, `interpret_allocation`.
- `scripts/solve_allocation.py`: `main`, `_run_selective_mckp`, `_run_legacy`;
  `scripts/generate_dataset.py`: argument, cache, worker, and publication boundaries.
- `tests/test_selective_mckp.py`, `tests/test_cli.py`, `tests/test_qubo.py`;
  generation test inventory; all three saved datasets; sample provenance;
  `data/README.md`, `pyproject.toml`, `uv.lock`, and `.github/workflows/checks.yml`.
- Related specs: [001](001-selective-mckp-dataset-workflow.md) supplies the
  loader/model; [002](002-configurable-dataset-generation.md) supplies generation.
  This spec consumes their current interfaces and does not close out spec 002.
  Its removal requirement supersedes spec 001's RAM-preservation agreement;
  historical acceptance evidence remains historical rather than being rewritten.
- Krajniak's [published paper](https://doi.org/10.1111/itor.70276): publisher
  article/data-availability information and indexed manuscript passages on
  decomposition and comparisons. Direct PDF retrieval failed; the complete
  PDF was not inspected. Algorithm-level details below were checked against
  the released source rather than inferred from the abstract.
- Released repository at **v1.1.2**, resolved commit
  **`c1764180c027f7e24ae8b134c01b96b15bc291df`**:
  [HLD](https://github.com/jkrajniak/knapsack-hld/blob/c1764180c027f7e24ae8b134c01b96b15bc291df/code/solvers/hld.py)
  (`HldAdapter`, phase helpers, splitting, sub-instance construction),
  [partition-optimal](https://github.com/jkrajniak/knapsack-hld/blob/c1764180c027f7e24ae8b134c01b96b15bc291df/code/heuristics/partition_optimal.py)
  (`PartitionOptimalAdapter`),
  [HiGHS adapter](https://github.com/jkrajniak/knapsack-hld/blob/c1764180c027f7e24ae8b134c01b96b15bc291df/code/solvers/highs.py)
  (`HighsAdapter`, `_build`, status translation),
  [MILP helpers](https://github.com/jkrajniak/knapsack-hld/blob/c1764180c027f7e24ae8b134c01b96b15bc291df/code/solvers/_milp_common.py),
  `code/solvers/base.py`, registry/package initializers,
  `code/instances/schema.py`, baseline/heuristic READMEs,
  `configs/hld_smac_best.json`, `pyproject.toml`, `uv.lock`, `LICENSE`,
  and upstream `tests/test_hld.py`, `test_partition_optimal.py`,
  `test_milp_baselines.py`.
- Installed mapper's `ScipyMilpSolver` implementation, installed highspy
  package metadata/API attributes, and official
  [highspy 1.15.1 metadata](https://pypi.org/project/highspy/1.15.1/).

### Current behavior and gaps

Quresal already validates upstream JSON, preserves `[profit, cost]`, and
builds weighted exactly-one models with synthetic skips. Its Selective-MCKP
CLI runs simulated annealing and reports raw selections without repair. Only
the legacy RAM CLI runs `ScipyMilpSolver`. There is no Selective-MCKP reference
runner, HLD implementation, partition baseline, common classical result
contract, or comparison report. The inspected API pages accurately describe
these boundaries; no immediate API correction is needed.

The RAM compatibility surface includes both `data/ram_allocation_*.json`
fixtures, `quresal.model`, union model types/imports in `quresal.qubo`, format
dispatch and `_run_legacy` in the solver CLI, RAM-only tests, and current
README/API/data documentation. The user explicitly added complete removal
of that surface to this draft; retaining aliases or a legacy execution path
is no longer a requirement.

The problem statement's historical implementation-status paragraphs predate
spec 001. Its model/research requirements remain authoritative; those paragraphs
are not evidence that loading and weighted choices remain unimplemented.
QAOA, Ising execution, and full QUBO equivalence certification remain future work.

The released repository has a Python >=3.12 package requirement and eager
imports of unrelated solvers. Importing the entire package would add unnecessary
dependencies. The selected algorithms need only a data container, HiGHS,
NumPy, and standard-library utilities/concurrency after adapting the interfaces.

### Starting state

Before this task wrote files:

```text
 M README.md
 M data/README.md
 M docs/api/README.md
 M docs/specs/002-configurable-dataset-generation.md
?? docs/api/generation.md
?? scripts/generate_dataset.py
?? tests/test_generate_dataset.py
```

These edits belong to earlier work. Starting status and hashes of tracked and
untracked repository files are saved in `/tmp/quresal-003-draft-start.json`.
Drafting changes only this spec. Re-snapshot before any later implementation.

For the RAM-removal revision, the working tree was clean; the previous draft
and prior generation work were already present in the checkout. The revision
starting status/hashes are in `/tmp/quresal-003-ram-revision-start.json`.
Only this spec is edited in this revision; the deletions below are proposed
implementation work, not files deleted during drafting.

## Requirements and examples

### R1. Implementation source, dependencies, and Python support

Adapt the selected **released implementations** into Quresal's namespace,
using its existing `SelectiveMckpData` instead of upstream Pydantic models.
Preserve the released three-phase HLD method, sequential class partitioning,
and equal-budget comparator. Do not substitute a newly invented heuristic or
import the entire upstream package.

Keep `requires-python = ">=3.11,<3.14"`. Add **`highspy==1.15.1`** as a direct
project dependency. It is already installed and locked transitively through
CVXPY; its installed/PyPI metadata requires Python >=3.9, and NumPy is already
a direct dependency. Thus this adds one explicit dependency declaration and
**no new runtime distribution** to the current lock graph. Direct highspy access
preserves the released solver integration and exposes incumbent validity,
dual bounds, seeds, and thread settings that the existing mapper wrapper does
not expose through its constructor.

Update the root package dependency edges in `uv.lock` intentionally for this
feature; retain existing package versions and do not perform a general upgrade.
The release's own lock uses highspy 1.14.0: using Quresal's existing 1.15.1 is
an explicit reproducibility difference, recorded in every result. No upstream
Pydantic, joblib, SCIP, CBC/PuLP, SMAC, or YAML dependency is needed here.
After normal project installation, solving saved files is offline and requires
neither an upstream checkout nor a separate cached solver environment.

Retain the upstream MIT notice and identify adapted files/symbols, commit,
original source SHA-256 hashes, and each local deviation in
`third_party/knapsack-hld/README.md` and `LICENSE`. Include attribution in
derived source files and the distributed package's notices. Source retrieval
is implementation preparation, never a solver runtime action.

### R2. Input and allocation semantics

Accept the existing Selective-MCKP data/schema. Revalidate public Python inputs
because direct dataclass construction currently bypasses loader validation.
Reuse/extract the loader's checks without changing its contract. Legacy RAM
data is not accepted by the new baseline API/CLI.

Maximize original profit, with at most one original option per group and
weighted total cost <= original `B`. Public results use the existing model's
option numbering: **0 = skip; original JSON option j = result option j+1**.
Return one option for every group in input order. Preserve duplicate/zero
options, coefficients, metadata, and saved files; do not add physical skip
items to JSON, recompute B, or introduce RAM increments, minima, or penalties.
The classical solvers operate on the original constrained problem, without QUBO.

Reject Boolean/coerced/fractional invalid inputs and invalid configuration with
`ValueError` naming the field. Additionally reject solver inputs whose B,
individual coefficients, sum of all profits, or sum of all costs exceeds
`2**53 - 1`, rather than silently losing integer precision on conversion to
HiGHS doubles. This is a baseline-only numerical boundary, not a loader change.
Backend numerical/model errors within that envelope are reported honestly;
the envelope is not a claim of numerical robustness for arbitrary huge inputs.

### R3. Python interface and settings

Add `quresal.baselines` with these public contracts (no package-root re-exports):

```python
BaselineConfig(
    partitions: int = 2,
    hld_iterations: int = 20,
    hld_alpha: float = 0.9,
    hld_lambda_max: float | None = None,
    time_limit_s: float = 60.0,
    solver_seed: int = 7,
    batch_jobs: int = 1,
)

solve_baseline(data, method, *, config=None) -> BaselineResult
compare_baselines(data, *, config=None) -> BaselineComparison
validate_baseline_result(data, result) -> None
```

`data` is `SelectiveMckpData`; methods are exactly `highs`, `partition_optimal`,
and `hld`. Comparison runs those methods in that order on identical data,
with a separate per-method time limit. Unknown methods are invalid.

Use frozen dataclasses for configuration/results. Require positive integer
partitions, iterations, and batch jobs; finite alpha in [0,1]; finite positive
optional lambda maximum and time limit; integer seed in [0, 2**31-2]. Reject
Boolean numeric arguments. Resolve `config=None` to the documented defaults.
Effective partitions are `min(partitions, N)` and effective jobs are
`min(batch_jobs, effective_partitions)`. Record requested and effective values.

The defaults deliberately favor the small project instances: two partitions
instead of the release constructor's eight. HLD's iteration/alpha defaults
match the constructor (20 and 0.9); they are **not** its SMAC-tuned experiment
settings (35, 0.998, K=58, lambda_max=80.745). Fix native HiGHS threads to one
for global and batch solves, including parallel mode. Record this setting.
Expose batch-level parallelism only; use `ThreadPoolExecutor` as in the release.
No thread count, seed, or tuned configuration is inferred from dataset metadata.

### R4. Full-instance HiGHS reference and validated results

Build the released selective binary MILP directly with highspy: original
N*M variables, one <=1 row per group, one weighted-budget row, maximization.
Set presolve on, native output off, seed explicitly, threads=1, and
`mip_rel_gap=0.0`, `mip_abs_gap=0.0` for both global and inner solves.
Check native option/build/run return statuses.

Read an incumbent only when native solution-validity/primal-status information
indicates one exists. Require every value to be finite and within 1e-6 of
binary 0 or 1; then round and independently check cardinality, indices, integer
cost <= budget, and integer profit. Never convert an arbitrary fractional
relaxation into an allocation or select the largest fractional entry per group.
Reject inconsistent reported totals or invalid selections. Multiple optimal
allocations need not use a particular tie-breaking rule in HiGHS.

`BaselineResult` contains:

| Field | Contract |
| --- | --- |
| `method` | One of the three method identifiers |
| `status` | `optimal`, `feasible`, `timeout`, or `error` |
| `choices` | Length-N tuple of model option indices, or None on error |
| `profit`, `total_cost` | Independently recomputed integers, or None on error |
| `feasible` | True only for a validated returned allocation |
| `proven_optimal` | True only for a certified full-instance `highs` result |
| `solution_source` | `solver`, `all_skip_fallback`, `mixed_fallback`, or None on error |
| `wall_time_s` | End-to-end method time, including model construction and validation |
| `metadata` | Native status/bound/gap, configuration, versions, source identity, phase/batch diagnostics, and deviations |

Reserve outward `optimal`/`proven_optimal=True` for a valid global HiGHS
incumbent with native optimal termination and a finite global upper bound
matching integer profit within 1e-6, without a method timeout/error. Retain
native bounds/statuses in metadata, including any certificate obtained after
the method deadline; it does not qualify as this run's exact reference.
A valid incumbent without that certificate is feasible or timed out, never
an exact reference. Nonfinite or unavailable numeric diagnostics serialize
as null. Never use subproblem bounds as a global upper bound.

All-skip is always feasible for valid inputs. A timeout without an incumbent
may return it as an explicitly labeled fallback, with status `timeout` and
no optimality certificate. Batch timeouts may combine validated batch
incumbents with skip fallbacks (`mixed_fallback`). Record native incumbent
availability separately from fallback feasibility. Fractional/invalid returned
solutions and native errors produce `error`, null allocations/totals, and a
diagnostic; they are not silently repaired into successful runs. An infeasible
native status for this always-skip-feasible model is also an error.

`validate_baseline_result` checks the result shape, enum fields, strict integer
choice indices (excluding Boolean values), totals, feasibility, certificate and
fallback consistency. It raises `ValueError` for an inconsistent result; a
well-formed error result has null choices/totals/source and feasible=False.
Metadata has stable top-level keys `source`, `versions`, `config`, `native`,
`timings`, `batches`, `hld`, `deadline_exceeded`, and `error`. Non-applicable
objects are null and non-applicable batch lists are empty. `source` records the
repository/release/commit, `adaptation_revision="quresal-baselines-v1"`, source
hashes and deviation IDs; `versions` records Python, NumPy, highspy, and HiGHS.
`native` records status, primal status, solution validity, objective, dual bound,
gap and native run time; batch entries carry the same native diagnostics.

### R5. Partition-optimal and HLD

For both methods, split classes into K consecutive balanced groups, with
the first N mod K batches receiving one extra class. Keep local/global class
and option mappings exact. Solve every batch with the same HiGHS configuration
and concatenate selections. Store batch membership, integer cap, selected
cost/profit, native termination/certificate, fallback source, and timings.

**Partition-optimal:** allocate `floor(B/K)` to each batch and leave any
integer remainder unused, as the release does. Its name describes optimal
inner subproblems, not global optimality. Record
`partition_subproblems_optimal=True` only if all batch solves are certified;
otherwise false. Outward status is feasible or timeout, with
`proven_optimal=False`, even if it happens to match the reference.

**HLD:** preserve the released phases:

1. Bisect lambda on [0, lambda_max] for the configured iteration count. In
   each class pick the first original option attaining a strictly positive
   running maximum of `p-lambda*c`; otherwise skip. If selected total cost
   exceeds B, move the lower bound up; otherwise move the upper bound down.
   Return the final upper bound as in the release and record the trajectory.
   Default lambda_max is the ceiling of max p/c over positive costs, floored
   at 1; free-profit items do not contribute to that bound. An explicit
   override is used unchanged. Record whether it is at least the sufficient
   derived bound and whether the final upper bound stayed at the override;
   do not silently clamp it or advertise a certificate of heuristic quality.
2. Compute each batch's estimated cost C_k using the same strict-positive,
   original-order selection. With C=sum C_k >0, assign
   `floor(B*(1-alpha)/K + B*alpha*C_k/C)`; otherwise assign `floor(B/K)`.
   Compute this budget floor with rational arithmetic using `str(alpha)`
   to avoid floating-point off-by-one caps. Retain integer remainder unused.
3. Solve the budgeted subproblems as above. Record lambda, estimated costs,
   allocated caps, equal-split fallback, phase timings, and per-batch outcomes.

For K=1, explicitly allocate the entire B, avoiding a floating-point floor
artifact. Both methods then solve the full-instance problem; their profits
must match a certified global solve when all solves finish. They still retain
their own method labels and do not serve as the comparison's exact reference.

HLD is raw HLD: sequential class ordering, zero rebalance rounds, HiGHS inner
solver, no guarded selection against partition-optimal. It can underperform
partition-optimal. No acceptance criterion requires otherwise.

### R6. Compatibility fixes and termination budget

These are deliberate, approved-scope deviations from v1.1.2, retained as
explicit discussion points for future algorithm work:

Use stable provenance IDs: `DEV-1` for Quresal data/Python/dependency adaptation,
`DEV-2` for zero-cap support, `DEV-3` for incumbent/certificate validation,
`DEV-4` for rational floors/K=1, `DEV-5` for project solver/default settings,
and `DEV-6` for deadline/status handling. Record the applicable IDs and their
descriptions with each method's source metadata.

- The release uses `max(1, floor(share))` for proportional HLD caps and
  `max(1, budget)` when constructing either method's sub-instance. For B=1,
  K=2, this can permit total cap/spending 2. Remove both minimum-one clamps.
  Internal batch problems permit **zero budgets** and retain zero-cost choices.
  Do not replace zero caps by one or reduce K merely to hide this issue.
- Validate nonnegative integer caps and `sum(caps)<=B` before solving. Apply
  the rational-floor/K=1 rules above. Validate merged selections against the
  original B after solving; never tolerate a `B+K` overspend.
- Replace the release's permissive fractional extraction with R4's incumbent
  checks. Preserve error/timeout distinctions through all batches; HLD must
  not report success just because its final clock check precedes the deadline.

Use one monotonic deadline per method, beginning at method entry, including
validation, price search, allocation, model construction, and native solves.
Check it between phases/iterations and before constructing or starting a batch;
pass the actual positive remaining time to HiGHS after model construction.
Never replace exhausted remaining time with a new 0.001-second solve.
Do not start queued batches after expiry. Their selections are skip fallbacks.
Any expired phase, native time-limit status, or timed-out batch makes the
method's status timeout unless an error has higher precedence.

This is a cooperative limit: Python work and native solver shutdown can overrun
it. Record actual wall time and `deadline_exceeded`; do not promise a hard
process-kill limit. In parallel mode, in-flight native calls finish and results
are validated. Phase-3 wall time and each batch's native/model-build times are
separate; summed batch times can exceed wall time. Report preparation/phase
times explicitly rather than implying that their overlapping sums equal wall
time. The CLI separately reports load/report/end-to-end time.

### R7. Comparison and result persistence

`BaselineComparison` contains the effective config, results in fixed method
order, per-method metrics, and HLD-versus-partition metrics. Derive:

- Resource utilization = validated cost/B.
- With a certified positive global reference P*, gap percent =
  `100*(P*-P)/P*`, plus absolute gap P*-P. With P*=0, percentage is null and
  the absolute gap is reported. Without a certificate or a valid candidate,
  exact gaps are null and an explicit reason is supplied. Do not relabel a
  timed-out reference incumbent as P* or clamp contradictory negative gaps
  to zero; surface the inconsistency as an error.
- HLD gain over partition = P_HLD-P_PO; percentage gain uses P_PO as
  denominator only when positive. A negative gain is a valid heuristic outcome.

Do not report feasibility/success **rates** from one run, aggregate experiments,
or assert quantum advantage. Fallback-based comparisons retain their labels.

Add `scripts/run_baselines.py` with `main(argv=None) -> int`:

```bash
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json --method hld --partitions 2 --batch-jobs 2 --json
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json --output results/sample-baselines.json
```

Positional dataset uses the existing loader. `--method` is `compare` (default)
or one method. Flags `--partitions`, `--hld-iterations`, `--hld-alpha`,
`--hld-lambda-max`, `--time-limit`, `--solver-seed`, and `--batch-jobs` map to
R3; defaults are identical. Relative paths resolve against launch directory.
The existing Selective-MCKP annealer workflow remains supported. Both CLIs
use only the Selective-MCKP loader; RAM commands and format dispatch are
removed under R8.

Default stdout is a concise method/status/profit/cost/gap/time table plus
selections and settings, labeling heuristic, fallback, and unavailable-reference
outcomes. `--json` makes stdout one JSON document without progress/native logs.
Optional `--output PATH` writes that same structured report independently of
stdout format. Create missing parent directories. Refuse an existing output,
including a dangling symlink, unless `--overwrite` is given; reject
`--overwrite` without `--output`. Preflight conflicts before solving and recheck
on publication. Reject output paths that alias the input dataset or its
provenance sidecar, even with overwrite. Stage a complete report beside its
destination; use exclusive
creation without overwrite and atomic replacement with overwrite. Preserve old
output on caught staging/publication failure and clean temporary files.
Concurrent writers and crash-durable output are outside scope.

The JSON envelope contains `schema_version: 1`, dataset absolute path and exact
byte SHA-256, N/M/B and generation metadata, requested/effective configuration,
results, comparison metrics, and CLI timings. Choices are arrays; None is null;
all numbers are finite; serialization uses UTF-8, indentation, trailing newline,
and `allow_nan=False`. Source identity includes paper DOI, release/commit,
adaptation revision, applied deviations, Python/NumPy/highspy/native HiGHS
versions, and fixed native settings. A Python `to_dict()` on each result and
comparison supplies the same JSON-compatible result/metric structure.

Exit 0 for completed validated runs, including honest timeouts/unavailable
reference; exit 2 for invalid arguments/schema/configuration or output conflict;
exit 1 for filesystem, backend, validation, or publication failures. Runtime
error results may be serialized for diagnosis, with null allocation/totals.
Invalid inputs produce no allocation report. Diagnostics go to stderr.

### Independently checkable examples

Use the existing tiny table (metadata follows the existing loader fixture):

```json
{"N":2,"M":2,"B":4,
 "items":[[[8,4],[3,1]],[[7,3],[2,2]]],
 "correlation":"uncorrelated","f":0.5,"seed":7,"generator_version":"0.1.0"}
```

Enumerating its nine selective decisions gives global optimum **10**, cost 4,
model choices **(2,1)**. Partition-optimal with K=2 has caps (2,2), choices
(2,2), profit **5**, cost 3. HLD with K=2, alpha=1, iterations=4,
lambda_max=4 tests midpoints 2, 1, 1.5, 1.75, with costs 4, 7, 7, 4;
final lambda is 1.75, demands (1,3), caps (1,3), profit **10**, cost 4.
The partition gap is 50%, HLD gain is 5 / 100%, and utilizations are .75 / 1.
This configured example demonstrates phase semantics, not general quality.

For N=2, M=1, B=1, items `[[[8,1]],[[7,1]]]`, equal caps are (0,0):
partition profit is 0 and global optimum is 8. No valid merged result spends 2.
For items `[[[5,0]],[[7,2]]]` at the same B, profit 5 from the free choice is
feasible even in a zero-cap batch. All-zero-profit data has exact optimum 0;
percentage reference gaps are undefined. Tied optima are tested by objective
and feasibility, not an arbitrary solver-dependent selection.

Invalid examples include B=true, a negative cost, a malformed directly
constructed data object, partitions=0/True, NaN alpha, infinite time limit,
negative/oversized solver seed, unknown method, and numerically unrepresentable
integer inputs. A backend vector containing 0.4/0.6 is not a valid incumbent.

### R8. Remove RAM datasets and compatibility completely

This is an intentional breaking removal, with no deprecation period,
compatibility shim, import alias, format adapter, alternate RAM entry point,
or automatic conversion of unit increments into Selective-MCKP choices.

Delete these implementation/data/reference files:

- `data/ram_allocation_3x3.json` and `data/ram_allocation_5x5.json`.
- `src/quresal/model.py`, including `Workload`, `AllocationData`,
  `AllocationModel`, `load_data`, and `build_allocation_model`. Do not repurpose
  `quresal.model` as a bridge to the Selective-MCKP API.
- `tests/test_qubo.py`, whose four cases cover only the removed RAM fixtures.
  Its RAM-specific optimum/annealer expectations cease to be product requirements.
- `docs/api/model.md`, the retired RAM API reference. Remove its active links
  rather than retain a compatibility reference page.

In `src/quresal/qubo.py`, remove the `quresal.model` import and
`AllocationModel | SelectiveMckpModel` unions. `QuboModel.allocation_model`
and `build_qubo` accept `SelectiveMckpModel` alone. Preserve the existing
Selective-MCKP converter, explicit-penalty handling, annealer settings,
converter-based decoding, and truthful feasibility reporting. No new QUBO
algorithm, energy-equivalence claim, or annealing-quality guarantee is introduced.

In `scripts/solve_allocation.py`, remove `_run_legacy`, the legacy model and
`ScipyMilpSolver` imports, RAM output, schema auto-detection, and mixed-format
branching. Call `load_selective_mckp_data` directly for every input, with
schema/JSON validation errors producing argparse exit 2 and no allocation
report. Keep the positional dataset and existing Selective-MCKP execution,
penalty selection, output, and raw infeasibility handling.

There is no special RAM-schema recognizer left behind. For example, the
following previously supported RAM input is now rejected as a malformed
Selective-MCKP input (missing required fields):

```json
{"name":"old","capacity_gb":2,
 "workloads":[{"name":"worker","minimum_ram_gb":1,"incremental_utilities":[5]}]}
```

A complete valid
Selective-MCKP object with an extra `workloads` or `capacity_gb` metadata key
is handled like any other extra top-level metadata: ignored according to the
existing loader contract. It neither activates another model nor triggers
the former mixed-format error. The baseline CLI follows the same loader policy.

Remove `tests/test_cli.py::test_legacy_commands` and update obsolete mixed-schema
expectations. Retain and rerun the Selective-MCKP loader, independent model
enumeration, saved-sample QUBO round trip, CLI reporting, and generation tests.
Use new S2 exact-reference coverage for the target model; do not transplant
the RAM objectives 46/58 or require the Selective-MCKP annealer to be optimal.

Update `README.md`, `data/README.md`, `docs/api/README.md`,
`docs/api/cli.md`, `docs/api/qubo.md`, and `docs/api/selective-mckp.md` to remove
RAM commands, fixtures, API links, variable ordering, and compatibility claims.
Update the current-implementation paragraphs in `AGENTS.md`, `docs/WORKFLOW.md`,
and `PROBLEM_STATEMENT.md` to reflect the actual resulting Selective-MCKP
capabilities. Keep research mathematics, workflow rules, and historical spec
decisions/evidence intact. A brief breaking-removal note can identify what
was removed; it must not advertise a supported RAM workflow.

Verification includes a removal inventory and import/link review: active source,
scripts, tests, and current user/API docs must not import, execute, or advertise
the deleted model/datasets. Negative tests may embed a tiny old-schema object
to verify generic rejection; that is not a retained dataset or compatibility
layer. Historical specs may retain old paths and evidence as history, explicitly
superseded by this requirement; current-code/current-doc checks exclude those
historical records. Do not remove NumPy/SciPy or unrelated dependencies merely
because the RAM path used them; dependency changes remain R1's focused scope.

## Non-goals

- Guarded HLD, greedy, BISSA, TRS-2008, mcknap-style, SCIP, or CBC execution.
- QAOA, Ising changes, QUBO algorithm changes beyond removal of RAM model
  compatibility, annealer comparisons/repair, or changing the
  Selective-MCKP mathematical model or dataset-generation workflow.
- Paper-scale benchmark reproduction, sweeps, tuning, new correlation families,
  alternate class ordering, rebalancing, hard process deadlines, or general
  performance/optimality guarantees for HLD.
- Installing the full upstream project, upgrading Python, solver-specific
  cached environments, runtime code downloads, or unrelated dependency upgrades.

## Clarifications and decisions

Actual answers below came from this chat on 2026-12-03. Recommendations are
distinguished from user decisions; Q5 supplies explicit technical delegation.

| ID / stage | Question and alternatives | Actual user answer / resulting decision | Affected work |
| --- | --- | --- | --- |
| Q1 / Intent | HLD+HiGHS, add partition-optimal, or all released methods? Recommended the three-method scope. | “HLD + exact HiGHS + partition-optimal (Recommended: selected research baselines plus the equal-budget comparator)” | R1/R4/R5; AC-1–AC-6; S1–S5 |
| Q2 / Intent | Python only, Python+CLI/structured comparison, or full sweeps? Recommended Python+CLI. | “Run a saved dataset through Python and a CLI, with structured results and comparison metrics (Recommended)” | R3/R7; AC-1/AC-7/AC-8; S1/S6/S7 |
| Q3 / Technical planning | Isolated automatic runtime, minimal in-project adaptation/dependencies, or supplied checkout? Recommended isolation; user selected a different approach. | “Identify the minimal dependencies to implement the algorithms and add them under the current project's python version.” Keep >=3.11,<3.14; adapt release code to current data; promote existing highspy 1.15.1 to direct dependency. | R1; AC-9; S2/S7 |
| Q4 / Technical planning | Narrow zero-budget/incumbent fixes versus unmodified execution with rejected cases? Recommended fixes. | “Pick 1 but keep that in mind for future discussions”. Apply and prominently record the fixes/deviations in R6 and source provenance; revisit explicitly in future algorithm discussions. | R4–R6; AC-3–AC-6; S2–S5 |
| Q5 / Technical planning | Agent chooses remaining API/result/CLI contracts, settings, timeouts, metrics, TDD and small validation budget, or asks individually? | “Yes, choose sensible details and document all decisions in the draft (Recommended)”. Delegated details are specified throughout R1–R7 and the plan below; no implementation authorized. | All remaining requirements, ACs, and slices |
| Q6 / Intent revision | Should legacy RAM compatibility remain in the baseline feature? | “The spec should also remove the old ram allocation dataset and drop its compatibility design completely.” Remove both RAM fixtures, model/API, dispatch, tests and active documentation under R8. Use Q5's technical delegation for the concrete removal plan; no further clarification is needed and implementation remains unauthorized. | R8; AC-8/AC-9/AC-10; S0/S7 |

Confirmed understanding: provide the three methods on unchanged saved data via
Python and a separate CLI; adapt pinned released code within the current
Python range and minimal current dependency graph; apply explicit feasibility
and incumbent fixes; distinguish certified global references from heuristics,
timeouts, and fallbacks; persist reproducible reports. The user delegated
remaining technical choices, not implementation or a broader experiment.
The revised scope additionally removes the entire RAM compatibility surface;
only Selective-MCKP data/models/workflows remain supported. The old preservation
requirements are superseded, not carried into the implementation plan.
No intent or technical-planning question remains pending.

## Acceptance criteria

| ID | Observable outcome | Verification method |
| --- | --- | --- |
| AC-1 | Public config, methods, option numbering, data/config validation and serialization follow R2/R3/R4. | Direct Python contract/invalid-input tests; existing loader regression; JSON round trip. |
| AC-2 | Global HiGHS agrees with independent selective enumeration and exposes a valid certificate only when warranted. | Tiny table, saved 4x2 enumeration, skip/free/zero/tied cases; controlled native status/bound tests. |
| AC-3 | Fractional, missing, inconsistent, nonfinite or infeasible backend solutions never become valid solver allocations; timeouts/fallbacks are explicit. | Controlled native response fixtures and independent integer recomputation. |
| AC-4 | Partition-optimal uses the exact consecutive partition/floor-budget rule, correct mappings, and truthful subproblem status. | Tiny case profit 5, N=5/K=2 membership ((0,1,2),(3,4)), K=1 equivalence, B<K/free-choice boundaries. |
| AC-5 | Adapted HLD matches the specified search/allocation phases and preserves all intended feasibility fixes. | Four-iteration hand case; all-zero-demand fallback; alpha=0; K=1; zero costs; constrained/overlarge K; sum caps <= B and merged feasibility. |
| AC-6 | Shared deadlines/parallel orchestration and error precedence work without overspending or silently losing timeout status. | Fake-clock/subsolver tests, queued-expiry tests, out-of-order completed batches; one small real parallel solve checked against independent optima. |
| AC-7 | Comparison formulas, undefined cases, negative heuristic gains, fallback labels and absent exact certificates are correct. | Fixed-result arithmetic tests including positive/zero optimum and failed/timed-out reference. |
| AC-8 | New CLI runs saved Selective-MCKP inputs, prints truthful text/JSON, protects/persists output and retains the Selective-MCKP annealer workflow, with both CLIs using the sole supported input schema. | Subprocess sample, controlled error/timeout/output tests, file failure injection, generic old-schema rejection and retained Selective-MCKP CLI regressions. |
| AC-9 | Adaptation attribution, dependency scope, Python compatibility and current API docs are complete. | Source/dependency diff review, Python 3.11/3.13 checks, small real integration set, full repository gates, API/docs review. |
| AC-10 | Both RAM fixtures, the RAM module/public API, QUBO model compatibility, CLI branches/imports, obsolete tests and active documentation are removed, without aliases or replacement RAM support; target-model behavior remains covered. | S0 rejection/removed-import/extra-metadata tests and Selective-MCKP regressions; review deleted-file inventory and active-source/current-doc references against R8. |

### Validation/resource budget

Mandatory tests use tiny local tables, the saved sample, bounded enumeration
(at most 5 groups and 3 original options), controlled backend/clock fixtures,
and actual small highspy solves. Do not use network in normal pytest runs.
Do not assert exact wall-clock thresholds or a heuristic quality ordering.

For final real integration, use the existing generation launcher for eight
instances: N=4, M=2, R=10, f=.5, seeds 0/1, each of four correlations.
Save under a temporary output directory, preserving provenance, and also run
the existing 4x2 sample. Run all three methods with five seconds per method,
seed 7, K=2 and one native thread; independently enumerate every instance.
Allow one additional sample parallel check with two batch jobs. The 28 solves
have at most 140 seconds of requested method budget plus setup/overhead.
Require all tiny global references to certify; failures remain unfinished
criteria. This validates integration, not the paper's performance claims.
If real generation/setup is blocked, record the limitation rather than
substitute mocked generation as integration evidence.

## Test-driven implementation plan

The approved plan below was executed after implementation authorization. Tests
use independent arithmetic/enumeration rather than implementation helpers or
upstream permissive assertions as oracles. Actual Red/Green evidence and reused
coverage are recorded below.

| Slice | AC IDs | Proposed test path and names | Inputs / independent expected assertions | Intended Red | Focused command |
| --- | --- | --- | --- | --- | --- |
| S0 | AC-10/AC-8/AC-9 | `tests/test_cli.py::test_ram_schema_is_rejected`, `test_selective_extra_metadata`, `tests/test_selective_mckp.py::test_removed_ram_api_is_unavailable`, retained sample/model/QUBO tests | Inline old-schema object exits 2 with a Selective-MCKP required-field error and no allocation; full valid Selective-MCKP with extra `workloads`/`capacity_gb` metadata succeeds; importing `quresal.model` raises `ModuleNotFoundError`; saved sample still loads, builds 12 allocation bits, converts and reports actual totals. | Old RAM command succeeds, old module imports, and former mixed-format dispatch rejects a valid Selective-MCKP object. Existing target-model tests may already pass and count as reused coverage. | `uv run --locked pytest tests/test_cli.py tests/test_selective_mckp.py` |
| S1 | AC-1 | `tests/test_baselines.py::test_config_validation`, `test_direct_data_validation`, `test_result_contract_and_serialization` | R2/R3 invalid values; choices (2,1) map to profit 10/cost 4; malformed choice lengths/indices/totals rejected; error nulls and finite JSON. | Missing public baseline API/validator. | `uv run --locked pytest tests/test_baselines.py -k 'config or direct_data or result_contract'` |
| S2 | AC-2/AC-3/AC-9 | `tests/test_baseline_highs.py::test_exact_matches_enumeration`, `test_incumbent_validation`, `test_certificate_and_timeout_status` | Tiny optimum 10; saved sample enumerated independently; all-skip/free/zero/tied cases; fake native statuses/validity/0.4–0.6/NaN/duplicate picks/mismatched bound. | Missing native adapter and certificate/strict extraction behavior. | `uv run --locked pytest tests/test_baseline_highs.py` |
| S3 | AC-4/AC-3 | `tests/test_baseline_decomposition.py::test_partition_optimum`, `test_partition_membership_and_mapping`, `test_partition_zero_caps`, `test_partition_k_one` | Tiny profit 5/cost 3/caps (2,2); balanced N=5/K=2 split; B=1,K=2 cannot spend 2; free item survives zero cap; K=1 profit equals independently enumerated global optimum. | Missing equal-budget adapter or unsafe budget/mapping behavior. | `uv run --locked pytest tests/test_baseline_decomposition.py -k partition` |
| S4 | AC-5 | `tests/test_baseline_decomposition.py::test_hld_hand_trajectory`, `test_hld_allocation_boundaries`, `test_hld_k_one`, `test_hld_lambda_override` | R7 hand case costs (4,7,7,4), lambda 1.75, demands/caps (1,3), profit 10; alpha=0/fallback floors; zero coefficients; B<K; unused remainder; K>N; override caveat; no imposed HLD>=PO assertion. | Missing HLD phases or required budget corrections. | `uv run --locked pytest tests/test_baseline_decomposition.py -k hld` |
| S5 | AC-3/AC-6 | `tests/test_baseline_decomposition.py::test_shared_deadline`, `test_parallel_mapping`, `test_batch_status_precedence` | Controlled clock proves shrinking limits and no expired batch launch; native timeout with/without incumbent; late completions; error > timeout > feasible; deterministic mapping and original-budget validation. | Per-batch fresh budgets, lost status, invalid merge, or missing parallel orchestration. | `uv run --locked pytest tests/test_baseline_decomposition.py -k 'deadline or parallel or status'` |
| S6 | AC-7 | `tests/test_baselines.py::test_comparison_metrics`, `test_uncertified_reference`, `test_zero_denominators`, `test_negative_hld_gain` | Exact 10/PO5/HLD10 gives PO gap50%, gain5/100%; optimum0 uses absolute gap; timed-out reference gives null exact gaps; worse HLD retains negative gain; invalid candidate cannot acquire gap. | Missing comparison/formulas or dishonest reference labeling. | `uv run --locked pytest tests/test_baselines.py -k 'comparison or reference or denominators or gain'` |
| S7 | AC-8/AC-9/AC-10 | `tests/test_baseline_cli.py::test_saved_sample_command`, `test_json_report`, `test_error_exit_codes`, `test_output_protection_and_failure`, retained `tests/test_cli.py` | Real sample and controlled outputs; exact-byte dataset hash; finite JSON/schema; no log pollution; generic old-schema rejection and ignored extra metadata; file/symlink conflicts; caught failed writes preserve old output; Selective-MCKP annealer output remains supported. | Missing baseline script, serialization/publication, or documented exit behavior. | `uv run --locked pytest tests/test_baseline_cli.py tests/test_cli.py` |

S0 (before baseline additions):

- [x] **Red:** Add the retirement/schema tests before removing any RAM behavior;
  observe the intended command/import/dispatch failures. Record already-passing
  Selective-MCKP regression coverage without manufacturing failures.
- [x] **Green:** Delete the two RAM fixtures, `src/quresal/model.py`,
  RAM-only `tests/test_qubo.py`, and `docs/api/model.md`; remove the CLI branch,
  imports/format discrimination, QUBO union types and RAM command tests. Add no
  compatibility aliases or migration adapter. Update affected current docs.
- [x] **Refactor:** Simplify the sole-schema CLI while retaining its
  Selective-MCKP reporting helper and semantics; rerun the focused command and
  generation tests. Review deletions/imports/current-doc references against R8.

S1:

- [x] **Red:** Write public/config/data/result contract tests and observe missing APIs.
- [x] **Green:** Add `src/quresal/baselines.py` contracts/validation; extract
  shared loader validation in `selective_mckp.py` only as necessary, preserving
  existing load/build behavior. No baseline solver yet.
- [x] **Refactor:** Share schema/total checks if useful; rerun S1 and loader tests.

S2:

- [x] **Red:** Write actual tiny-reference and controlled native-response tests.
  An absent highspy installation is setup failure, not valid behavioral Red.
- [x] **Green:** Promote highspy to a direct dependency with a minimal lock
  update; add `src/quresal/_baseline_highs.py`, adapted from the release's
  model builder, with incumbent/certificate/status handling and zero-cap support.
  Add upstream notices/source mapping. Wire `solve_baseline(..., "highs")`.
- [x] **Refactor:** Separate native-status interpretation from validation;
  rerun S0–S2 and retained target-model enumeration/QUBO regressions.

S3:

- [x] **Red:** Add partition/mapping/zero-cap tests before decomposition code.
- [x] **Green:** Add `src/quresal/_baseline_decomposition.py` with adapted
  splitting, equal allocation, internal batch representation (B may be zero),
  sequential solving, and merged validation; wire partition-optimal.
- [x] **Refactor:** Share batch result translation and exact integer accounting;
  rerun S1–S3. Do not weaken B<K assertions to match upstream clamps.

S4:

- [x] **Red:** Add independently fixed trajectory and budget-boundary tests.
- [x] **Green:** Adapt released HLD price search and demand allocation in the
  decomposition module; preserve source tie behavior, implement rational floors,
  K=1 cap and nonnegative zero caps; wire HLD and diagnostic provenance.
- [x] **Refactor:** Reuse partition batch solving without changing phase logic;
  rerun S1–S4. Compare adapted functions to pinned source and deviation list.

S5:

- [x] **Red:** Add fake-clock, queued batch, mixed result, and parallel tests.
- [x] **Green:** Extend shared orchestration with a method-wide deadline,
  bounded executor, truthful timeout/error aggregation, and labeled fallback
  handling. Preserve validated integer totals and global ordering.
- [x] **Refactor:** Consolidate clock/status handling; rerun decomposition/native
  tests and one real two-worker tiny case. Do not assert scheduler speedup.

S6:

- [x] **Red:** Add fixed-result arithmetic and unavailable-reference tests.
- [x] **Green:** Add `BaselineComparison`, `compare_baselines`, JSON-compatible
  `to_dict()` methods and the R7 metrics in `baselines.py`.
- [x] **Refactor:** Centralize undefined-metric reasons and numeric serialization;
  rerun all baseline API/native/decomposition tests.

S7:

- [x] **Red:** Write CLI/subprocess/controlled-output/publication tests.
- [x] **Green:** Add `scripts/run_baselines.py`; validate inputs/settings/output
  conflicts before solving, format human/JSON reports, and safely persist the
  single report. Retain the Selective-MCKP annealer behavior after S0's
  intentional removal of RAM support and format dispatch.
- [x] **Refactor:** Share report construction with Python serialization, then
  rerun both CLIs and retained Selective-MCKP input/annealing/generation tests.

Documentation/configuration and final verification (no behavioral Red needed
for prose/configuration-only changes):

- [x] Add `docs/api/baselines.md`; update `docs/api/README.md`,
  `docs/api/cli.md`, `docs/api/qubo.md`, `docs/api/selective-mckp.md`,
  `data/README.md`, and `README.md` with the
  implemented interface, numbering, numerical limits, commands, dependencies,
  statuses, metrics, cooperative limits, and recorded upstream deviations.
  Keep proposed contracts out of current API docs until implemented.
- [x] Complete R8's deletion/current-reference audit and current-status updates
  in `AGENTS.md`, `docs/WORKFLOW.md`, and `PROBLEM_STATEMENT.md`. Preserve
  historical spec evidence; record that RAM compatibility is superseded here.
- [x] Complete MIT/source provenance, ensure notices are included in the
  built distribution, and review derived code against pinned originals.
- [x] Extend the existing CI check job to Python **3.11 and 3.13**, retaining
  its locked install/lint/format/test steps. Locally run the required gates
  and a Python 3.11 baseline smoke/regression check when an interpreter is
  available; disclose unavailable matrix execution rather than claiming it ran.
- [x] Perform the nine-instance/one-parallel real validation within the stated
  budget, preserving generated inputs/provenance/evidence in temporary storage.
- [x] Review the final diff against every criterion and record all actual
  Red/Green/refactor outcomes, integration evidence, dependency changes,
  limitations, and the task-only changed-file tree.

## Verification evidence

Implementation authorized on **2026-12-03** by the user's explicit
“PLEASE IMPLEMENT THIS PLAN” request containing the complete S0–S7 plan.
The implementation starting snapshot is
`/tmp/quresal-003-implementation-start.json`. At that point only this spec had
pre-existing edits (the RAM-removal revision); those requirements were preserved.
No subagents were used. Review below is self-review.

### Setup and baseline

- `uv sync --locked` initially failed because the configured cache at
  `/home/genyonguyen/Data/uv` is read-only. The existing-venv fallback
  `.venv/bin/python -m pytest -q` established **146 passing tests**.
- `UV_CACHE_DIR=/tmp/quresal-uv-cache uv sync --locked` initially succeeded.
  Later dependency/build resolution required registry access that sandbox DNS
  could not provide. Network-enabled `uv lock` and `uv sync --locked` completed
  successfully under the approved dependency work. No automatic approval review
  rejected an action; temporary-cache locked commands now run normally.
- Promoted highspy1.15.1 to a direct dependency. Removed incidental marker-order
  churn from uv's lock output: the final lock diff adds only the root dependency
  and its requires-dist entry. Parsed old/new lock package identities confirm
  **all 140 package identities/versions are unchanged**.
- Retrieved pinned upstream source through the GitHub connector. Original UTF-8
  bytes, source hashes and MIT notice are recorded in the source manifest and
  `third_party/knapsack-hld/`; source preparation copies are under
  `/tmp/quresal-003-upstream`. Normal solver execution never downloads code.

Commands below used the existing venv while locked resolution/build access was
blocked. Final gates used uv with the temporary cache; the fallback was not used
as a substitute for final locked installation/testing.

### Actual TDD results

| Slice / criteria | Red command and observed missing behavior | Green and refactor evidence |
| --- | --- | --- |
| S0 / AC-8/AC-9/AC-10 | `UV_CACHE_DIR=/tmp/quresal-uv-cache uv run --locked pytest tests/test_cli.py tests/test_selective_mckp.py -q --tb=short`: **3 failed, 76 passed**. Old RAM command succeeded, removed API still imported, and old dispatch rejected valid Selective-MCKP with extra metadata. | Added the retirement changes and removed the explicitly retired RAM-only tests. Same two modules plus `tests/test_generate_dataset.py`: **143 passed**. Simplified sole-schema runner, narrowed QUBO model types, and later consolidated current-documentation cleanup into the same change. |
| S1 / AC-1 | `.venv/bin/python -m pytest tests/test_baselines.py -q --tb=short` (initial invocation through temporary-cache locked uv): collection failed on missing `quresal.baselines`. | Contract/validation tests plus `tests/test_selective_mckp.py`: **109 passed**. Shared the existing schema parser with strict typed-input checks; frozen results and JSON copies added. |
| S2 / AC-2/AC-3/AC-9 | `.venv/bin/python -m pytest tests/test_baseline_highs.py -q --tb=short`: collection failed on the missing native adapter. | Native, contract, and Selective-MCKP tests: **123 passed**. Added selective MILP, local certificates, validated incumbents and source attribution. Unrelated uv cache/build failures were diagnosed separately and are not Red evidence. |
| S3 / AC-3/AC-4 | `.venv/bin/python -m pytest tests/test_baseline_decomposition.py -q --tb=short`: **5 failed**, all reaching missing partition implementation. | Decomposition/native/contracts: **65 passed**. Shared balanced partition mapping and integer accounting; zero caps remain zero and free choices survive. |
| S4 / AC-5 | `.venv/bin/python -m pytest tests/test_baseline_decomposition.py -k hld -q --tb=short`: **13 failed**, reaching missing HLD phases. | Decomposition/native/contracts: **78 passed**. Search and allocation derive from pinned HLD source, with rational floors, full-budget K=1 and explicit bracket diagnostics. |
| S5 / AC-3/AC-6 | `.venv/bin/python -m pytest tests/test_baseline_decomposition.py -k 'deadline or parallel or status' -q --tb=short`: **4 failed, 1 passed**. Tests exposed expired queued native work, absent parallel execution, invalid merged totals escaping as an exception, and unchecked phase expiry. | Decomposition/native/contracts: **83 passed** after bounded workers, shared deadline checks and error/status propagation. The pre-existing real-output assertion passed before parallelization and was recorded as existing coverage, not manufactured Red. |
| S6 / AC-7 | `.venv/bin/python -m pytest tests/test_baselines.py -k 'comparison or reference or denominators or gain' -q --tb=short`: **4 failed** on missing comparison API. | Decomposition/native/contracts: **87 passed**. Fixed independent arithmetic covers 50% partition gap, gain5/100%, zero/absent references and negative HLD gain. Contradictory candidate profit is rejected, not clamped. |
| S7 / AC-8/AC-9/AC-10 | `.venv/bin/python -m pytest tests/test_baseline_cli.py -q --tb=no`: **11 failed, 5 errors** on the missing script. An initial test draft had eight false-positive invalid-argument passes because a missing script also exits2; requiring argparse diagnostics corrected those tests before implementation. | New and retained CLI tests: **30 passed**. Report construction reuses Python serialization/metrics; staged exclusive publication and overwrite protection cover caught failures. Ruff import/format refactoring preserved behavior. |

Self-review added meaningful regressions before the corresponding fixes:

- `tests/test_baselines.py -k 'final_validation or certificate_requires'`:
  **2 failed**, then passed. Final validation was missing from measured method
  time/deadline enforcement; manually constructed certificates did not require
  native incumbent validity flags. Both were corrected, and comparison fixtures
  gained the actual required native flags without weakening arithmetic assertions.
- Combined `-k 'numerical_envelope or malformed_metadata or oversized_numeric'`
  selections across baseline API/CLI tests: **3 failed**, then **3 passed**.
  Oversized solver inputs were being classified as execution errors instead of
  input exit2; invalid result metadata was not consistently rejected; huge numeric
  config values leaked OverflowError. Added preflight validation and consistent
  ValueError handling. Existing valid assertions remained unchanged.

### Real generated-instance integration

Executed `/tmp/quresal-003-validate.py` using the existing generation launcher and
its verified warm cache at `/tmp/quresal-002-integration/cache`. No checked-in
input/provenance was overwritten. Evidence is saved under
`/tmp/quresal-003-validation-ujxu_064/`:

- Eight fresh generated inputs and provenance pairs: N=4, M=2, R=10, f=.5,
  seeds0/1 across all four correlations, plus the existing saved sample.
- Nine CLI comparison reports and one two-worker HLD report: **28 method solves**,
  five-second per-method budget, K=2, solver seed7, native threads1.
- Independent enumeration of all 81 selective decisions for each instance;
  independent recomputation of every returned choice's cost/profit and checks
  against the original budget. Every global reference certified and matched
  enumeration; every returned allocation passed its independent checks.
- Total validation script wall time: **12.96 seconds**, within the agreed
  140 seconds of requested method budgets plus setup/overhead.

| Input | Enumerated/global HiGHS profit | Partition-optimal | Raw HLD |
| --- | --- | --- | --- |
| Existing 4x2 sample | 34 | 26 | 26 |
| inversely_strongly, seed0 | 9 | 7 | 7 |
| inversely_strongly, seed1 | 12 | 8 | 8 |
| strongly, seed0 | 11 | 9 | 8 |
| strongly, seed1 | 15 | 10 | 13 |
| uncorrelated, seed0 | 19 | 13 | 13 |
| uncorrelated, seed1 | 20 | 20 | 19 |
| weakly, seed0 | 10 | 8 | 7 |
| weakly, seed1 | 13 | 8 | 13 |

The parallel saved-sample HLD profit was26. Lower HLD profits in some rows are
valid observed heuristic outcomes, not failed acceptance criteria. No general
quality ordering, solver-scale claim, or quantum advantage follows from this set.

### Acceptance evidence and repository gates

| Criterion | Observed evidence |
| --- | --- |
| AC-1 | Config/direct-data/result/serialization tests, malformed metadata and numeric-boundary regressions pass. |
| AC-2 | Native tiny/free/skip/zero/tied tests and all nine independently enumerated integration references pass; saved optimum34. |
| AC-3 | Controlled fractional/nonfinite/wrong-length/multiple-choice/over-budget responses fail safely; native validity, fallback, certificate and aggregate-status checks pass. |
| AC-4 | Tiny partition profit5/cost3, balanced mapping, zero caps/free choices and K=1 tests pass. |
| AC-5 | Exact four-step hand trajectory, demands/caps(1,3), profit10, fallback/alpha/zero-cost/overlarge-K/bracket/K=1 tests pass. |
| AC-6 | Fake-clock queue/phase expiry, barrier-based concurrent mapping, mixed statuses, final-validation expiry and real parallel tests pass. |
| AC-7 | Fixed-result metric, unavailable/zero reference, negative gain and contradiction tests pass. |
| AC-8 | Both Selective-MCKP CLIs pass subprocess/controlled-result tests; JSON, protected input/sidecar/output, symlink collision and caught publication failures pass. |
| AC-9 | Minimal dependency diff, unchanged140 locked packages, actual Python3.11/3.13 full suites, CI matrix, current API docs, source provenance and wheel notices verified. |
| AC-10 | Both RAM datasets, model module, RAM reference page and RAM-only tests deleted; no active RAM dispatch/imports/union model types remain. Sole-schema/removed-import/extra-metadata and retained target-model regressions pass. |

| Check | Observed result |
| --- | --- |
| `UV_CACHE_DIR=/tmp/quresal-uv-cache uv sync --locked` | Passed, including editable rebuild after dependency declaration; project active Python remains3.13.5. |
| `UV_CACHE_DIR=/tmp/quresal-uv-cache uv run --locked pytest -q --tb=short --basetemp=/tmp/quresal-003-pytest313` | **251 passed in16.84s**, Python3.13.5. |
| `UV_CACHE_DIR=/tmp/quresal-uv-cache UV_PROJECT_ENVIRONMENT=/tmp/quresal-003-py311 uv sync --locked --python 3.11` | Passed in a separate temporary environment with Python3.11.17 and the same lock. |
| `/tmp/quresal-003-py311/bin/python -m pytest -q --tb=short --basetemp=/tmp/quresal-003-pytest311` | **251 passed in17.03s**. The active project environment was not replaced. |
| `UV_CACHE_DIR=/tmp/quresal-uv-cache uv run --locked ruff check .` | All checks passed. |
| `UV_CACHE_DIR=/tmp/quresal-uv-cache uv run --locked ruff format --check .` | All36 checked files already formatted. |
| `git diff --check` | Passed; new/untracked files also checked separately for whitespace. |
| `UV_CACHE_DIR=/tmp/quresal-uv-cache uv build --offline --wheel --out-dir /tmp/quresal-003-dist` | Passed. Wheel contains exact upstream MIT notice, attribution README, source manifest and direct highspy requirement; no RAM module. |
| Documentation and source audit | Current relative links resolve; active code/docs have no retired imports/advertised RAM workflow. Historical specs retain original evidence. Saved Selective-MCKP input/provenance and generation implementation/tests remain unchanged. |

Review: **Self-review**, not separate-agent review. Reviewed tracked diff and all
new files against R1–R8/AC-1–AC-10, pinned originals/deviation records, numerical
examples, source/license packaging, failure paths, input/output protection,
Python compatibility and task ownership. Resolved the timing/certificate and
input/metadata/config-validation findings with observed Red/Green regressions.
No unresolved functional finding remains. Current docs were consolidated after
S7 instead of updated after each individual slice; all are in the same change.

## Acceptance closeout — 2026-12-06

The user stated “Accept the spec. Do the finishing works.” Acceptance is recorded
above; no requirement, public contract, mathematical assumption or experiment
budget changed during closeout.

The starting working tree was clean at commit `2658165`. A tracked/untracked
file-hash snapshot was saved to `/tmp/quresal-003-acceptance-start.json` before
editing. Closeout changes only this spec and `src/quresal/__init__.py`: record
acceptance and replace the stale RAM package description with the implemented
Selective-MCKP scope. These are documentation-only changes, so no behavioral
Red/Green cycle is needed.

A separate read-only agent reviewed the contracts, native validation,
decomposition, CLI publication, current API docs, attribution and recorded
acceptance evidence. Its sole actionable finding was the stale package
docstring, now corrected; no remaining concrete blocker was found. This review
is separate from the historical implementation self-review above.

Fresh closeout checks used Python 3.13.5 and the locked environment:

| Command | Observed result |
| --- | --- |
| `UV_CACHE_DIR=/tmp/quresal-uv-cache uv sync --locked` | Passed; 140 packages resolved, 131 installed packages checked. |
| `UV_CACHE_DIR=/tmp/quresal-uv-cache uv run --locked pytest -q --tb=short --basetemp=/tmp/quresal-003-acceptance-pytest` | **251 passed in 8.54s**. |
| `UV_CACHE_DIR=/tmp/quresal-uv-cache uv run --locked ruff check .` | All checks passed. |
| `UV_CACHE_DIR=/tmp/quresal-uv-cache uv run --locked ruff format --check .` | All 36 checked files already formatted. |
| `git diff --check` | Passed. |

The earlier temporary integration inputs/results, separate Python 3.11
environment, upstream preparation and built wheel are absent in this session.
Their historical execution evidence remains recorded above; those integration,
compatibility and packaging checks were not repeated during this documentation
closeout. No further experiment budget was used, and no remote CI run was
dispatched.

## Completion and limitations

Status **Accepted**; all AC-1–AC-10 are satisfied. The user accepted this spec
in chat on 2026-12-06. This task added classical baseline execution/comparison
and completely retired RAM compatibility, while preserving the user's
pre-existing spec edits.

Timeouts are cooperative and heuristics are not globally certified. Tiny
integration checks do not reproduce the paper's large-scale experiments.
Documented source adaptations, project settings and HiGHS1.15.1 differ from the
released experiment environment and must remain explicit in future discussions.
QAOA, Ising execution and full QUBO equivalence certification remain outside this
change. Local full-suite compatibility was verified on Python3.11 and3.13;
remote GitHub Actions has been configured but not dispatched by this task.
