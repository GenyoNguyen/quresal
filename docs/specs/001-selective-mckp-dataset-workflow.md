# Selective-MCKP sample allocation workflow

- Status: Accepted
- Spec ID: 001
- Approval: User approved the spec in chat, then explicitly requested implementation
  of the four-slice plan on 2026-12-03.
- Clarification: Resolved by the approved spec and explicit implementation plan.
- Acceptance: User requested in chat on 2026-12-03: “Let's wrap up the first
  spec ... Do the remaining tasks and mark it done.” Recorded as final acceptance
  after verifying that all implementation tasks and AC-1–AC-6 were complete.

## Goal

Run a saved sample from the agreed Selective-MCKP dataset through
`scripts/solve_allocation.py`: load, construct weighted configuration choices,
convert to QUBO, run the existing simulated annealer, decode, and report results.
Success means the workflow and its reporting work. A feasible or optimal
annealing allocation is **not** required for this change.

## Context read before drafting

- [Problem statement](../../PROBLEM_STATEMENT.md), especially sections 2,
  3.1–3.3, 4.1, and 4.3: pinned source, option semantics, and initial sample.
- [API index](../api/README.md), [data model](../api/model.md),
  [QUBO solver](../api/qubo.md), and [CLI](../api/cli.md).
- [Workflow](../WORKFLOW.md) and [template](TEMPLATE.md).
- `src/quresal/model.py`: `Workload`, `AllocationData`, `AllocationModel`,
  `load_data`, and `build_allocation_model`.
- `src/quresal/qubo.py`: `QuboModel`, `build_qubo`, `solve_qubo`, and
  `interpret_allocation`; `scripts/solve_allocation.py::main`.
- `tests/test_qubo.py`, both `data/ram_allocation_*.json` fixtures,
  `README.md`, `pyproject.toml`, and `.github/` file inventory.
- Referenced chat: [Find static allocation datasets](thread://01a23a7e-adde-7111-bd89-a6a98b267364?hostId=local),
  read using `read_thread`. The final agreement selected Krajniak's
  `knapsack-hld` dataset and HLD paper, replacing the earlier AlphaQ proposal.
- Pinned upstream [generator](https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/code/instances/generator.py)
  (`generate_instance`, `_draw_items`) and
  [schema](https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/code/instances/schema.py)
  (`InstanceModel`, `CorrelationKind`, `GENERATOR_VERSION`), read directly.
- Related feature specs: none; `TEMPLATE.md` was the only existing spec file.

At drafting time, the code read RAM-only JSON, reserved minimum RAM, and selected independent
unit-cost increments. It could not load upstream JSON or enforce mutually exclusive
weighted choices. The legacy CLI ran a SciPy MILP reference. The existing four test
cases cover only the two RAM fixtures and fixed-seed annealing observations.
The API docs accurately describe this boundary; no stale API correction was
identified. There is no dataset importer or generation workflow to extend.

The research target additionally includes verified QUBO equivalence, exact
references, HLD, and QAOA. This change supplies the data-to-annealer workflow
without claiming those research stages are complete. Accurate input semantics
and totals remain necessary even though solution quality is deferred.

Starting working tree, before this task's writes:

```text
 M PROBLEM_STATEMENT.md
 M README.md
 M scripts/solve_allocation.py
 M src/quresal/qubo.py
?? .github/
?? AGENTS.md
?? docs/
```

These are pre-existing edits, including the API docs/workflow. File hashes and
status were saved in `/tmp/quresal-01a23ad0-starting-files.json` and
`/tmp/quresal-01a23ad0-starting-status.txt` to distinguish task contributions.

## Requirements and examples

### Saved sample and provenance

1. Save `data/selective_mckp_4x2.json` from the **released upstream generator**
   at `v1.1.2`, using `N=4`, `M=2`, `R=10`, `correlation="uncorrelated"`,
   `f=0.5`, `seed=7`. This is an entire small generated instance, not a subset
   of a large instance with an inherited budget. Do not invent its coefficients
   or substitute a locally rewritten random generator.
2. Preserve the upstream JSON fields and `[profit, cost]` order; keep synthetic
   skip options out of the saved upstream instance. Preserve generated `B`.
3. Add `data/selective_mckp_4x2.provenance.json` with source repository, release,
   resolved commit, generator/schema source paths and SHA-256 hashes, all six
   generation parameters including `R`, recorded generator/runtime versions,
   and SHA-256 of the saved JSON bytes. The release tag and JSON's
   `generator_version` are different: the inspected schema uses `0.1.0`.
4. In `data/README.md`, record the actual upstream generation/export command,
   required upstream environment, serialization recipe, and a checksum check.
   Generate once during implementation; normal loading and tests work offline.
   Do not add upstream HLD dependencies to this project's lockfile or vendor
   the full upstream repository.

### Import and model boundary

Add a separate `src/quresal/selective_mckp.py` module, leaving the legacy
`quresal.model` loader/model API intact. Proposed symbols:

- `SelectiveMckpData`: immutable data container retaining `N`, `M`, `B`,
  `items` as nested tuples, `correlation`, `f`, `seed`, `generator_version`.
- `load_selective_mckp_data(path: Path) -> SelectiveMckpData`.
- `SelectiveMckpModel`: data, mapper `problem`, and
  `variables_by_group` in group-major/option-major insertion order.
- `build_selective_mckp_model(data: SelectiveMckpData) -> SelectiveMckpModel`.

The loader requires all upstream fields above. Require positive integer `N`,
`M`, and `B`; exactly `N` groups of exactly `M` two-element pairs;
nonnegative integer profits/costs; nonnegative integer seed; positive finite
numeric `f`; one of the generator's four correlation strings; nonempty string
`generator_version`. Reject Boolean values where numbers are required and
reject coercion of fractional/string coefficients. Preserve zero coefficients
if present in a valid input. Ignore extra top-level metadata. Raise `ValueError`
with the field or item location for schema errors. Filesystem and JSON syntax
exceptions may propagate. Compression support is outside this change.

For each group prepend one **in-memory** option `0` with profit/cost `(0, 0)`.
Original JSON option `j` becomes model option `j+1`, without reordering or
deduplication. Add binary `choice_{i}_{j}` variables, including skip choices:

```text
maximize    sum(profit[i,j] * choice[i,j])
subject to  sum_j choice[i,j] = 1             for every group i
            sum(cost[i,j] * choice[i,j]) <= B
```

Use generic resource units, no RAM minima, unit-cost substitution, utility
curves, or priority multipliers. There are `N*(M+1)` original bits: 12 for
the sample. Expand the QUBO model type annotations to accept this model as
well as the legacy model. Reuse converter-based interpretation; never decode
by slicing presumed slack positions.

For the new CLI branch only, pass penalty `1 + sum(all original profits)` to
`build_qubo`; retain its public default `20.0` and the legacy CLI behavior.
This follows the conservative integer-constraint bound in the problem
statement; the mapper supplies slack and objective sign conversion. Count
all resulting auxiliary bits. Full QUBO energy-equivalence certification and
penalty tuning remain future work; this penalty does not guarantee annealing
feasibility or optimality.

Hand-checkable valid input, unrelated to the generated benchmark sample:

```json
{
  "N": 2, "M": 2, "B": 4,
  "items": [[[8, 4], [3, 1]], [[7, 3], [2, 2]]],
  "correlation": "uncorrelated", "f": 0.5,
  "seed": 7, "generator_version": "0.1.0"
}
```

Choosing model options `(2, 1)` costs `1+3=4` and yields profit `3+7=10`.
Choosing skip twice is feasible with cost/profit zero. Selecting two options
in either group is invalid, even if within budget. Invalid examples include
`items[0][0]=[8]`, `N=3` with only two groups, `B=true`, and a negative cost.

### CLI workflow and reporting

Keep the required positional dataset argument. Detect Selective-MCKP inputs
by the presence of any `N`, `M`, `B`, or `items` key, and route them through
the new loader; reject mixed inputs containing `workloads` as ambiguous.
Otherwise use the existing RAM path. A malformed new-format file must not
silently fall back to RAM semantics. No new command options are required.

```bash
uv run --locked python scripts/solve_allocation.py data/selective_mckp_4x2.json
```

The new branch runs the same annealer (`reads=256`, `sweeps=2000`, `seed=7`)
and converter interpretation. Report dataset path, method `simulated
annealing`, group/original-option counts, budget, original and total QUBO
bit counts, penalty, energy, and constrained feasibility. Print every group's
selected model option indices and their original costs/profits; label option
zero as skipped only when it is the group's sole selected option. If zero
or multiple choices are active, print the actual selection and flag the
invalid group rather than arbitrarily choosing one option. Report raw total
selected cost against `B` and raw total selected profit, with infeasible
results explicitly labeled as such. Never describe an infeasible profit as
a valid allocation objective or claim optimality.

A completed annealing run exits successfully even if infeasible; that is an
observable workflow outcome. Do not repair, retry, or replace the sample with
a fabricated allocation to force success. The new branch need not run or
print the legacy MILP comparison. Preserve both legacy commands and their
existing output/reference behavior. New-input validation errors should exit
nonzero with a useful message and no allocation report.

## Non-goals

- Guaranteed feasible, optimal, or high-quality annealing results; algorithm
  changes, repair policies, exhaustive QUBO validation, or performance tuning.
- QAOA/Ising execution, HLD integration, exact-reference experiment harnesses,
  benchmark sweeps, GPU use, or reproduction of the paper's large experiments.
- Replacing legacy public APIs, adding general generation/download CLI tools,
  dependencies, a new lockfile, compressed inputs, or result persistence.
- Changing `PROBLEM_STATEMENT.md` to fit the implementation.

## Decisions and assumptions

| Decision or assumption | Recommendation and consequence | Resolution |
| --- | --- | --- |
| “Allocation shouldn't be correct for now” | Interpret as no solution-quality requirement; preserve input/model semantics and report actual feasibility/totals. | Approved in chat |
| Which sample? | Use the exact section 4.3 configuration, generated fresh with the released generator. | Approved in chat |
| Compatibility | Separate model module and additive CLI detection retain legacy functions and commands. | Approved in chat |
| Solver and reference | Reuse classical annealing; defer a new MILP/HLD comparison. | Approved in chat |
| Approval | Spec and four-slice implementation plan approved in chat on 2026-12-03. | Approved |

### Clarification record

No intent or technical question remains unresolved. The user approved this spec
in chat, then requested the implementation plan, and explicitly instructed
“PLEASE IMPLEMENT THIS PLAN” with the full four-slice plan on 2026-12-03.
That establishes the sample, separate API boundary, validation, compatibility,
solver settings, reporting, TDD cases, and experiment scope used here.

| Stage | Actual user answer / agreement | Affected work |
| --- | --- | --- |
| Intent | “The spec is approved.” Workflow success does not require solution quality, as defined by the approved spec. | AC-1–AC-6 |
| Technical planning | Explicit request to implement the complete four-slice plan, including fixed assumptions and verification. | S1–S4; no dependencies, QAOA, HLD, repair, or tuning |

## Acceptance criteria

| ID | Observable outcome | Verification method |
| --- | --- | --- |
| AC-1 | Released-generator 4×2 sample and provenance are saved, reproducible, and usable offline. | Compare fresh upstream generation to committed table/B; verify byte checksum and recorded recipe/parameters. |
| AC-2 | Loader preserves `[profit,cost]`, metadata, order, and coefficients; rejects specified invalid input. | Exact-value tiny-fixture and parameterized invalid-field tests. |
| AC-3 | Weighted exactly-one model includes explicit skips and 12 sample decision bits, without altering source data. | Enumerate tiny-case decisions against independent arithmetic; test all-skip feasibility with every positive option over budget. |
| AC-4 | New model converts, anneals, and decodes with the existing pipeline and specified run settings. | Real saved-sample smoke test: finite energy, binary vector, correct decoded length, Boolean feasibility, independent raw totals; no quality assertion. |
| AC-5 | CLI completes the new sample workflow offline and truthfully reports selections, totals, method, and feasibility, including invalid group selections. | Subprocess smoke test and controlled feasible/infeasible result tests; malformed/mixed schemas exit nonzero. |
| AC-6 | Both RAM APIs/commands remain supported; docs describe only implemented scope and limitations. | Existing four regressions, legacy CLI smoke tests, API/README review, and repository checks. |

## Test-driven implementation plan

Tests below are proposals, not created or executed during drafting. All expected
values come from explicit fixture arithmetic or upstream artifacts. No test
requires the annealer to be feasible or optimal on new inputs.

| Slice | AC IDs | Proposed test path and names | Inputs and independent expected assertions | Intended Red failure | Focused command |
| --- | --- | --- | --- | --- | --- |
| S1 | AC-1, AC-2 | `tests/test_selective_mckp.py::test_load_preserves_upstream_instance`, `test_invalid_instance`, `test_saved_sample_provenance` | Tiny JSON above retains pairs/metadata; invalid shapes, missing fields, Boolean/fractional/negative integers, invalid metadata rejected; sample has N=4/M=2 and matching checksum/parameters. | Missing loader/module and sample artifacts. | `uv run --locked pytest tests/test_selective_mckp.py -k 'load or invalid or provenance'` |
| S2 | AC-3 | `tests/test_selective_mckp.py::test_weighted_choices_match_independent_enumeration`, `test_skip_when_all_options_exceed_budget`, `test_sample_has_twelve_decision_bits` | Enumerate all 64 binary vectors for six tiny-model bits: feasible iff each triple sums to one and raw weighted cost <=4; objective equals raw profit; best feasible profit 10 at options (2,1). B=1 with all costs >=2 permits only skips. Sample has 12 bits; loader data unchanged. | Missing model builder/one-hot weighted constraints. | `uv run --locked pytest tests/test_selective_mckp.py -k 'choices or skip or decision_bits'` |
| S3 | AC-4 | `tests/test_selective_mckp.py::test_sample_qubo_round_trip` | Saved sample, specified penalty and annealing settings; finite energy, binary full QUBO bits, decoded length 12, Boolean feasibility, raw costs/profits agree with constraint/objective evaluation; total bits >=12. | Reuse existing pipeline if it already works; record existing coverage rather than inventing failure. | `uv run --locked pytest tests/test_selective_mckp.py -k qubo_round_trip` |
| S4 | AC-5, AC-6 | `tests/test_cli.py::test_selective_sample_command`, `test_selective_reports_actual_selections`, `test_selective_rejects_invalid_input`, `test_legacy_commands` | Real subprocess sample run exits 0 and prints required generic fields. Controlled vectors (2,1), all-skips, no active choices, multiple active choices, over-budget choices verify exact printed indices, raw totals, flags, and successful completion. Invalid/mixed inputs exit nonzero. Both old commands retain RAM/reference labels. | CLI tries legacy `workloads` access on new JSON; controlled-result reporting missing. | `uv run --locked pytest tests/test_cli.py` |

For S1:

- [x] **Red:** Add loader/provenance tests and observe missing APIs/artifacts;
  do not count unrelated import/environment failures.
- [x] **Green:** Generate/export upstream sample and provenance; implement the
  validated loader and data class in the new module.
- [x] **Refactor:** Consolidate field checks if useful; rerun S1.

For S2:

- [x] **Red:** Add independent vector-enumeration and skip tests before builder.
- [x] **Green:** Add explicit zero options, stable mapping, weighted objective,
  per-group equalities, and capacity inequality.
- [x] **Refactor:** Remove duplicated option indexing if useful; rerun S1–S2.

For S3:

- [x] **Red/existing coverage:** Add real pipeline test first; record whether
  existing duck-typed conversion already passes.
- [x] **Green:** Make only necessary integration changes and widen model type
  annotations in `qubo.py`; retain converter/annealer behavior and defaults.
- [x] **Refactor:** None anticipated; rerun S1–S3 plus legacy regressions.

For S4:

- [x] **Red:** Add subprocess and controlled-result tests before CLI changes.
- [x] **Green:** Dispatch input formats and print actual selected choices,
  costs/profits and violations. Extract a small reporting helper only if useful
  for controlled-result tests. Keep legacy behavior intact.
- [x] **Refactor:** Consolidate reporting arithmetic if useful; rerun CLI tests.

Documentation/formatting-only work does not need a behavioral Red test:

- [x] Update `README.md`, `docs/api/README.md`, `docs/api/cli.md`, and
  `docs/api/qubo.md`; add `docs/api/selective-mckp.md` and link it in the index.
  Update `docs/api/model.md` only if needed to clarify the parallel API.
- [x] Document actual sample generation/checksums in `data/README.md`.
- [x] Run `uv sync --locked`, then required repository checks; preserve lockfile.
- [x] Self-review the final diff against this spec and record any findings.
- [x] Record actual commands/results and return the task-only changed-file tree.

## Verification evidence

Implementation authorized on 2026-12-03. The implementation starting snapshot
is `/tmp/quresal-001-implementation-start.json`; it supplements the original
pre-draft snapshot, preserving later user workflow/README edits. No subagents
were used. Commands below ran from the repository root.

### Setup and baseline

- `uv sync --locked`: blocked by the configured cache being read-only at
  `/home/genyonguyen/Data/uv`.
- `UV_CACHE_DIR=/tmp/quresal-uv-cache uv sync --locked`: resolved the locked
  graph but could not fetch the Hatchling build requirement because DNS access
  to PyPI was unavailable. No manifest or lockfile was changed.
- Documented fallback `.venv/bin/python -m pytest`: **4 passed** before changes.
- Retrieved the annotated `v1.1.2` tag and resolved its commit through the GitHub
  connector: `c1764180c027f7e24ae8b134c01b96b15bc291df`.
- Retrieved unmodified generator/schema at that commit into a temporary directory.
  Created the isolated upstream venv and installed NumPy 2.5.4/Pydantic 2.14.4
  there (network-enabled installation), without changing project dependencies.
- The exact generation/export and independent regeneration/checksum commands
  are recorded in [data/README.md](../../data/README.md). Both generations
  matched table, `B=10`, and serialized bytes. Source hashes also matched.

| Slice / AC IDs | Red command and observed intended failure | Green command and result | Refactor and regression results |
| --- | --- | --- | --- |
| S1 / AC-1, AC-2 | `.venv/bin/python -m pytest tests/test_selective_mckp.py -k 'load or invalid or provenance'`: collection failed because the proposed `quresal.selective_mckp` module was absent. | Same command: **58 passed** after loader, sample and provenance were added. | Ruff formatting of the two new Python files; same focused command: **58 passed**. No behavioral refactor needed. |
| S2 / AC-3 | `.venv/bin/python -m pytest tests/test_selective_mckp.py -k 'choices or skip or decision_bits'`: **3 failed**, all importing the missing builder. | Same command: **3 passed** after weighted builder and constraint-order fix. | Constraints created after all variables, because the mapper fixes coefficient dimensions at constraint creation. Subsequent combined S1–S3/legacy run: **66 passed**. |
| S3 / AC-4 | Initial test attempt exposed the still-unfixed S2 constraint-dimension bug; it is not counted as a separate missing QUBO API Red. After fixing S2, `.venv/bin/python -m pytest tests/test_selective_mckp.py -k qubo_round_trip`: **1 passed** with the existing converter/annealer. Existing coverage recorded, no artificial Red. | Expanded only `QuboModel.allocation_model` and `build_qubo` annotations to the model union. Runtime solver unchanged. | `.venv/bin/ruff format src/quresal/selective_mckp.py src/quresal/qubo.py tests/test_selective_mckp.py`; `.venv/bin/python -m pytest tests/test_selective_mckp.py tests/test_qubo.py`: **66 passed**. |
| S4 / AC-5, AC-6 | `.venv/bin/python -m pytest tests/test_cli.py --tb=short`: **12 failed, 2 passed**; new-format input raised legacy `KeyError: workloads`, schema errors lacked useful CLI handling, and both legacy commands already passed. | Same command: **14 passed** after format dispatch and actual-selection reporting. | Extracted private branch runners, retaining legacy output and solver settings. Formatting/import/line-length fixes followed by full checks: **80 passed**, lint/format clean. |

S2 development also exposed a test-harness issue: mapper evaluation accepts lists
or NumPy arrays, not tuples. Enumeration inputs were converted to lists without
changing any expected feasibility/profit assertion. The dimension mismatch was
a separate implementation bug, fixed by registering all variables first.
S3 was initially exercised before S2 was fully Green; this ordering deviation
is recorded above rather than described as an independent successful Red slice.

| Criterion | Test, command, or artifact | Observed result |
| --- | --- | --- |
| AC-1 | Fresh upstream generation and source/sample checksum verification using the recipe in `data/README.md`; `test_saved_sample_provenance` | Passed; pinned commit, all six parameters, runtime/source hashes, and sample hash recorded. Saved instance has 4 groups × 2 original options and B=10. |
| AC-2 | S1 tests including all required/missing fields, malformed containers/pairs, invalid numeric metadata/coefficients, four correlations, zero coefficients, metadata retention and immutability | **58 passed**. |
| AC-3 | `test_weighted_choices_match_independent_enumeration`, `test_skip_when_all_options_exceed_budget`, `test_sample_has_twelve_decision_bits` | **3 passed**. All 64 tiny-model bit vectors agree with independent arithmetic; best feasible tiny-case profit 10. Skip-only case and 12 sample bits verified. |
| AC-4 | `test_sample_qubo_round_trip` | Passed with 256 reads, 2000 sweeps, seed 7 and penalty 60. Binary vectors, finite/consistent energy, decoded length, independently calculated totals and feasibility agree. No quality requirement asserted. |
| AC-5 | Sample subprocess and six controlled-result CLI cases; invalid/mixed-input subprocess cases | Passed. Actual selections, individual option pairs, group errors, raw totals, settings and feasibility reported. Infeasible controlled runs complete; invalid schemas exit nonzero without an allocation report. |
| AC-6 | Four original regressions, both legacy command smoke tests, API/README review and required checks with documented fallback | Passed. Existing API signatures/defaults and RAM output/reference preserved; project dependencies unchanged. |

Manual sample smoke command:

```bash
.venv/bin/python scripts/solve_allocation.py data/selective_mckp_4x2.json
```

Observed: exit 0, simulated annealing, 12 allocation/16 total QUBO bits,
penalty 60, energy -34.0, feasible True, model choices `(1, 1, 2, 1)`, raw
cost `10/10`, raw profit `34`. This fixed-seed observation is not a general
optimality/feasibility guarantee or a comparison with HLD/QAOA.

| Repository check | Observed result |
| --- | --- |
| `uv sync --locked` | Blocked by cache permissions; temporary-cache attempt blocked by PyPI DNS. Existing venv used per AGENTS.md. |
| `uv run --locked pytest` | Blocked by read-only configured cache; fallback `.venv/bin/python -m pytest`: **80 passed in 5.51s**. |
| `uv run --locked ruff check .` | Blocked by same cache; fallback `.venv/bin/ruff check .`: **All checks passed**. |
| `uv run --locked ruff format --check .` | Blocked by same cache; fallback `.venv/bin/ruff format --check .`: **22 files already formatted**. |
| `git diff --check` | Passed. Untracked task-added files separately checked with `git diff --no-index --check /dev/null <path>`: no whitespace diagnostics. |
| Dependency preservation | SHA-256 of `pyproject.toml` and `uv.lock` matches implementation starting snapshot. |
| Documentation links | Relative Markdown links in task-modified documentation resolve. |

Review: **Self-review**, not separate-agent review. Compared the implementation,
new files, tests, reporting, documentation and existing tracked diff against
AC-1–AC-6. Resolved mapper constraint-dimension issue, test tuple-input issue,
and Ruff import/line-length findings. No unresolved functional findings.
Pre-existing workflow instructions and research-document changes were preserved.
The research formulation was not edited; current implemented status is in the
README/API pages. New Python/JSON/docs files are included in task-only inventory,
not just the tracked Git diff.

## Completion and limitations

All AC-1–AC-6 are satisfied; status **Accepted**. User acceptance was recorded
on 2026-12-03. The workflow uses classical simulated annealing and may return
infeasible or suboptimal allocations, which are reported without repair.
Full QUBO energy-equivalence validation, HLD, an exact benchmark interface,
QAOA, and large-instance evaluation remain outside this change. Required
checks passed with the documented existing-venv fallback; locked `uv` commands
could not complete in this sandbox. No dependencies or lockfile changed.

### Final closeout audit — 2026-12-03

- Reviewed all acceptance criteria, evidence, and implementation checkboxes;
  no unfinished in-scope implementation task or unresolved finding remained.
- Compared the 17 reviewed implementation/test/documentation/dependency artifacts
  against the snapshot taken before spec 002: all were unchanged. Rechecked
  the saved sample's SHA-256 against its provenance and relative documentation
  links; both checks passed.
- Retained the recorded **80 passing tests**, clean Ruff lint/format checks,
  and documented venv fallback. Behavioral tests were not rerun for this
  documentation-only status update; there was no code change or new failure
  that would justify repeating them. `git diff --check` passed at closeout.
- This closeout changes only this spec's acceptance/status and audit record.
  Spec 002 remains Draft and is not part of this acceptance. The original
  task inventories remain intact; the closeout starting snapshot is
  `/tmp/quresal-001-closeout-start.json`.
