# Integrate Selective-MCKP QUBO solving and comparisons

- Status: Accepted
- Spec ID: 004
- Approval: User explicitly requested “PLEASE IMPLEMENT THIS PLAN” with the
  complete five-slice plan in chat on 2026-12-06.
- Acceptance: User stated “Accept the spec. Do the remaining works.” in chat
  on 2026-12-06.
- Clarification: Resolved; intent answered and remaining technical details
  explicitly delegated in chat on 2026-12-06.

## Goal

Run the existing simulated-annealing QUBO method alongside HiGHS,
partition-optimal, and HLD on the same saved Selective-MCKP dataset. Share its
formulation, fixed penalty, decoding, deadline, and result accounting with the
standalone allocator. Explain every comparison-runner argument in `--help`.

## Context read before drafting

- [Problem statement](../../PROBLEM_STATEMENT.md), sections 2–3.3 and 4:
  upstream `[profit, cost]`, explicit skips, weighted capacity, QUBO, exact
  validation, comparison metrics, and small-instance research boundaries.
- [API index](../api/README.md), [Selective-MCKP](../api/selective-mckp.md),
  [QUBO](../api/qubo.md), [baselines](../api/baselines.md),
  [CLI](../api/cli.md), and [generation](../api/generation.md).
- [Agent instructions](../../AGENTS.md), [workflow](../WORKFLOW.md),
  [template](TEMPLATE.md), and accepted specs
  [001](001-selective-mckp-dataset-workflow.md),
  [002](002-configurable-dataset-generation.md), and
  [003](003-classical-baseline-algorithms.md). Historical RAM behavior in those
  specs does not restore the removed compatibility surface.
- `src/quresal/selective_mckp.py`: `SelectiveMckpData`,
  `build_selective_mckp_model`, `SelectiveMckpModel`, and the loader/parser.
- `src/quresal/qubo.py`: `QuboModel`, `QuboResult`, `build_qubo`, `solve_qubo`,
  and `interpret_allocation`.
- `src/quresal/baselines.py`: `solve_baseline`, `compare_baselines`, `_summarize`;
  `src/quresal/_baseline_types.py`: `METHODS`, `BaselineConfig`,
  `BaselineResult`, `BaselineComparison`, `validate_data`, and
  `validate_baseline_result`.
- Both requested scripts; `tests/test_selective_mckp.py`, `tests/test_cli.py`,
  `tests/test_baselines.py`, `tests/test_baseline_cli.py`, `tests/conftest.py`;
  the baseline backend/decomposition test inventory; `README.md`,
  `pyproject.toml`, and the saved dataset, provenance, and `data/README.md`.
- Installed `qiskit-addon-opt-mapper==0.1.0` converter source:
  `OptimizationProblemToQubo`, `LinearInequalityToPenalty`,
  `InequalityToEquality`, `IntegerToBinary`, and `EqualityToPenalty`.
  This is local source inspection, not an executed equivalence experiment.

### Current behavior and gap

The dataset formulation **already exists**: the builder adds an explicit skip
and weighted exactly-one constraints, and `build_qubo(model, penalty=20.0)`
converts that problem to a penalized minimization QUBO. Reuse these components;
there is no need to invent a second allocation model. Existing tests enumerate
the constrained model and exercise a QUBO round trip, but do not independently
verify the full QUBO energy or its global minima.

The standalone script already anneals and reports actual selections, including
invalid groups, but overrides the API penalty with `1 + sum(profits)` and fixes
reads/sweeps/seed internally. The comparison API/CLI accepts only the three
constrained classical methods. Its result validator requires every non-error
allocation to be feasible; it cannot represent an infeasible annealing sample.
The annealer has no deadline support. Comparison arguments have no individual
help descriptions. Current API descriptions of these behaviors match the code;
future contracts below must not be published as implemented during drafting.

QAOA and Ising execution remain research goals. Installed Qiskit dependencies
do not supply an implemented quantum solver. This change adds bounded QUBO
validation, not a universal fixed-penalty equivalence certificate.

### Starting state

The working tree was clean before drafting. Starting HEAD, status, and file
hashes are recorded in `/tmp/quresal-004-draft-start.json`. Drafting changes
only this spec; re-snapshot before a later implementation. No tests or solver
experiments have been run for this draft.

## Requirements and examples

### R1. Preserve the allocation model and document its QUBO

Preserve input schema, original order and duplicate options, nonnegative
integer coefficients, and original budget. Option `0` is the synthetic
zero-profit/zero-cost skip; original JSON option `j` maps to model option
`j+1`. Select exactly one option per group and maximize original profit under
the weighted budget. Do not normalize profits/costs or change the dataset.

For allocation bits `x`, zero options included, the general slack formulation is

\[
E(x,z)=-\sum_{i,j}p_{ij}x_{ij}
 +20\sum_i\left(\sum_jx_{ij}-1\right)^2
 +20\left(\sum_{i,j}c_{ij}x_{ij}+s(z)-B\right)^2.
\]

For `k=floor(log2(B))`, the installed mapper's bounded slack weights are
`1, 2, ..., 2**(k-1), B-(2**k-1)`, with the power-of-two prefix empty for
`B=1`. Their binary sums cover every integer `0..B`, never exceed `B`, and
may have duplicate representations. For example, `B=4` uses `(1,2,1)` and
`B=10` uses `(1,2,4,3)`.

Retain mapper shortcuts. In particular, a unit-cost budget `sum(x)<=1`
with at least two nonzero terms can instead use `20*sum_{a<b} x_a*x_b`,
with no budget slack bits. This has the same constraint's zero-penalty set,
but differs from the general slack polynomial on some invalid assignments.
Document and test that distinction rather than requiring identical
coefficients for every input. Count actual converted variables; decode with
the converter rather than assuming a slack count or slicing a bit vector.

Use the existing API default **20.0** for both constraint penalties in both
runners. Remove the standalone profit-dependent override. Keep the existing
Python `build_qubo(..., penalty=...)` override, but add no penalty CLI flag,
automatic bound selection, tuning, scaling, or retry. The fixed value does
not satisfy the problem statement's conservative `penalty > sum(profits)`
bound for the saved sample (profit sum 59), although failure of that sufficient
bound alone does not prove that this particular QUBO has an invalid minimum.
Report original feasibility independently on every returned candidate.

Expose converted variable names on `QuboModel` as an appended
`variable_names: tuple[str, ...] = ()` field, populated by `build_qubo` from
the converted problem. Existing five-argument construction remains possible.
Names identify the reported bits; mapper-generated auxiliary spelling is not
a new stable naming convention.

### R2. Shared Python method and settings

Add method identifier `qubo` to `solve_baseline` and `METHODS`. Its backend is
explicitly labeled `simulated_annealing`. Default comparison order becomes
`highs`, `partition_optimal`, `hld`, `qubo`; each receives identical data and
its own time budget. Use a private `src/quresal/_baseline_qubo.py` adapter to
build, convert, anneal, decode, and independently account for the candidate.
Both scripts consume that shared method; neither duplicates the formulation
or candidate-selection logic. Keep existing public function signatures except
the additive settings/deadline additions described here.

Append `qubo_reads: int = 256` and `qubo_sweeps: int = 2000` to
`BaselineConfig`, preserving existing positional fields. Reject Boolean,
non-integer, zero/negative reads, and negative sweeps with field-naming
`ValueError`; zero sweeps remains a supported random-initialization run.
Use the existing `solver_seed` for annealing, distinct from the instance seed.
Existing partition/HLD settings apply only to those methods. Keep the API's
penalty default unchanged and pass no dataset-dependent penalty.

Reuse existing strict input validation and its `2**53-1` envelope at shared
entry points; this does not promise exact QUBO floating-point arithmetic at
that scale. Reject nonfinite generated coefficients, energies, or malformed
solver vectors as execution errors. Do not broaden dependencies or regenerate
the lockfile. Imports and result attribution must remain method appropriate:
QUBO is local Quresal code, not an adaptation of the upstream HLD solver.

### R3. Truthful result contract and comparison metrics

For a completed feasible QUBO candidate, return existing top-level fields with
`status="feasible"`, one model option per group, independently recomputed
integer profit/cost, `feasible=True`, `proven_optimal=False`, and
`solution_source="solver"`. Matching HiGHS profit does not create a certificate.

Add QUBO-only `status="infeasible"` for a completed infeasible candidate.
Set top-level `choices`, `profit`, and `total_cost` to null, `feasible=False`,
`proven_optimal=False`, and `solution_source="solver"`. Preserve its actual
candidate in `metadata.qubo`. Never select an option arbitrarily from an
invalid group, repair, retry, substitute all-skip, or select a different read
according to constrained feasibility. Retain the existing annealer's selection
of the lowest-energy final state across reads.

The QUBO metadata object contains:

- `backend="simulated_annealing"`, `penalty=20.0`, requested `reads`, `sweeps`,
  and `seed`, plus `sweeps_completed`;
- `allocation_variables`, `qubo_variables`, `variable_names`, `raw_bits`,
  decoded `allocation_bits`, and `selected_options_by_group`;
- `energy`, recomputed from the full returned bit vector including the constant,
  and `annealer_energy`, the incrementally tracked solver value;
- `raw_profit`, `raw_total_cost`, `invalid_groups` (indices without exactly one
  choice), and `budget_excess=max(0, raw_total_cost-B)`.

These candidate-dependent fields are null when a deadline expires without a
candidate. Metadata uses ordinary JSON-compatible scalars and lists, not NumPy
arrays/scalars. Record local implementation attribution and Python/NumPy/mapper
versions. Keep common `config`, `timings`, `deadline_exceeded`, and `error`
metadata; native/HLD diagnostics are non-applicable. Time allocation-model
construction, QUBO conversion, annealing, and decoding/validation separately,
in addition to the entire method wall time. Do not collect sample histories,
feasibility rates, or success rates from a single returned candidate.

Extend validation only for the QUBO result variants; preserve all existing
classical certificate, feasible-incumbent, error, and fallback checks. Validate
raw bit lengths/binary values, selection indices, integer arithmetic, status,
source, and feasibility consistently. Backend/decoding failures remain
`status="error"`, with null valid allocation fields and an error diagnostic.

Use existing exact-gap arithmetic only for feasible candidates and a certified
HiGHS reference. Infeasible/unavailable candidates have null utilization and
gaps; retain existing `invalid_candidate`/`no_certified_reference` reasons.
Raw invalid profit cannot enter gap arithmetic or trigger an above-optimum
comparison. HLD-versus-partition metrics retain their existing meaning.

### R4. Cooperative per-method deadline

Apply `time_limit_s` to QUBO validation, allocation-model construction,
conversion, initialization/annealing, and postprocessing. Use one absolute
`time.perf_counter()` deadline per method. Check between construction stages
and annealing sweeps; construction and vector operations already in progress
are not forcibly interrupted. Record actual wall time and overruns.

Extend the low-level API compatibly:

```python
solve_qubo(qubo, reads=256, sweeps=2000, seed=7, *, deadline=None) -> QuboResult
# Append defaults, preserving QuboResult(bits, energy):
# timed_out: bool = False
# sweeps_completed: int | None = None
```

`deadline=None` retains existing unbounded work-count behavior. A supplied
deadline must be finite numeric, excluding Boolean. Raise `TimeoutError` if
already expired before initialization; the adapter translates it into a
timeout result without a candidate. If initialization has produced states,
return the lowest-energy current state when the deadline is observed, with
`timed_out=True` and the actual completed sweep count. Check before each sweep
and before returning. Do not change the temperature schedule, RNG ordering,
temperature-step meaning, or final-state selection for unexpired runs.

The shared result uses `status="timeout"` whenever the complete method exceeds
its deadline, whether or not a candidate is feasible. A feasible candidate
retains its valid top-level allocation; an infeasible candidate retains only
its raw metadata and null valid allocation fields. With no candidate, both are
absent and the source is null. Never fabricate a skip fallback for QUBO.
Errors take precedence over timeout. Classical timeout behavior is unchanged.

### R5. Comparison CLI, help, and report compatibility

Add `--method qubo`; include it in default `compare`. Add `--qubo-reads 256`
and `--qubo-sweeps 2000`; use existing `--solver-seed` and `--time-limit` for
this method as well. No solver runs for help or invalid arguments.

Every existing and new argument needs readable help covering purpose,
applicability, units/valid range when relevant, and defaults. Use argparse's
default-value formatter where appropriate. Explain:

- `dataset`: saved Selective-MCKP JSON; `--method`: comparison/method selection
  and QUBO's classical simulated-annealing backend;
- `--partitions`/`--batch-jobs`: applicable decomposition methods and effective
  caps; HLD iterations, budget-mixing alpha, and derived/overridden lambda bound;
- `--time-limit`: positive seconds per method, all stages, cooperative deadline;
  `--solver-seed`: algorithm randomness, distinct from dataset generation;
- QUBO reads versus sweeps (one proposed flip per read per sweep), with zero
  sweeps allowed and fixed penalty 20.0 explained in the description/epilog;
- `--json`, `--output`, `--overwrite`: stdout format, saved JSON destination,
  replacement requirement, and protected input/provenance paths.

Human output includes the QUBO method/backend, status, settings, bit counts,
energy, feasibility, and raw selections/totals when infeasible. Missing valid
profit/cost/gap fields display as unavailable, not as zero. Keep all other
method rows, labels, and HLD-versus-partition information.

Bump the CLI envelope to **`schema_version=2`** for all methods because the
method/status/configuration contract expands. Keep existing keys, hash and
dataset metadata, metric formulas, timing boundaries, and atomic publication
protections. There is no in-repository report reader to migrate; document the
version change for external consumers. No legacy version-output flag is added.
Completed feasible, infeasible, and timeout runs exit 0; invalid input/config
or output conflicts exit 2; execution/report/publication errors exit 1.

### R6. Standalone allocator

Keep the required positional dataset and detailed per-group human report,
including original option costs/profits, explicit skips, invalid selections,
raw totals, and clear infeasibility labeling. Route solving through
`solve_baseline(data, "qubo", ...)` and render its shared raw diagnostics.
Report fixed penalty 20.0, actual settings, status, timing, and bit counts.
Do not invoke a classical reference automatically.

Expose `--reads`, `--sweeps`, `--solver-seed`, and `--time-limit`, corresponding
to the shared defaults 256, 2000, 7, and 60 seconds. Add argument descriptions.
Change the script entry contract to `main(argv=None) -> int` and direct
execution to `SystemExit(main())`. Use the same 0/1/2 exit meanings as R5;
filesystem failures get a concise diagnostic. A timeout without a candidate
prints that fact and no invented group selections. No standalone JSON/output
mode or method selector is needed.

### Independent examples

1. Existing tiny fixture: `N=2, M=2, B=4`,
   `items=[[[8,4],[3,1]], [[7,3],[2,2]]]`. Constrained optimum is profit 10,
   cost 4, choices `(2,1)`; all-skip has profit/cost zero. Independently
   enumerating all 512 QUBO assignments at penalty 20 must recover that
   optimum, including constant/sign/slack checks. This is exact enumeration,
   not a required annealing outcome.
2. Fixed-penalty counterexample: `N=1, M=2, B=2`,
   `items=[[[21,1],[21,1]]]`. A legal choice has energy -21 with matching
   slack. Selecting both original options has profit 42, cost 2, and energy
   `-42+20=-22`; the fixed penalty therefore permits an infeasible global
   minimum. All 32 assignments are cheap to enumerate. This must be reported
   honestly rather than causing automatic penalty growth or repair.
3. Controlled candidates for example 1: no active choice in a group; skip plus
   a positive choice; two positive choices; or `(1,1)` with cost 7/profit 15.
   All are infeasible, retain exact raw diagnostics, and have no exact gap.
4. Unit-cost `B=1` with three positive-option variables exercises the mapper's
   pairwise shortcut; `B=1,2,3,4` exercise slack boundaries on weighted cases.
   Include zero-cost/profit options, duplicate alternatives, all positive
   choices over budget, and zero exact optimum.
5. Invalid `--qubo-reads 0`, `--qubo-sweeps -1`, `--time-limit nan`, and
   malformed input exit 2 with field-naming errors and no allocation report.

## Non-goals

QAOA/Ising execution, a new annealer, best-visited-state tracking, penalty tuning,
repair or feasibility filtering, universal optimality guarantees, data generation
changes, batch experiment sweeps, paper-scale performance claims, new dependencies,
RAM compatibility, and changing the research model to fit solver results.

## Clarifications and decisions

| ID / stage | Question | Options, tradeoffs, recommendation | Actual user answer or explicit delegation and decision | Affected work |
| --- | --- | --- | --- | --- |
| Q-1 / Intent | Which QUBO execution backend? | Reuse annealing; QAOA adds a separate unimplemented research stage. Recommended annealing only. | “Use existing simulated annealing only (Recommended)” | R1–R6; all slices |
| Q-2 / Intent and model | Which fixed penalty coefficients? | API default 20 versus standalone profit-dependent value; one shared scalar versus separate penalties. | “Use the api defaults” → retain `build_qubo` default 20.0 for both constraints; remove standalone override. | R1–R3, R6; S1–S3, S5 |
| Q-3 / Intent | Include QUBO in default comparison? | Four methods by default versus opt-in. Recommended include. | “Include QUBO by default (Recommended)” | R2, R5; S3–S4 |
| Q-4 / Intent and reporting | What if the returned candidate is infeasible? | Preserve raw result versus select feasible samples/fallback. Recommended preserve, no repair. | “Report it as infeasible, retain raw selections/totals, omit exact gaps, and exit successfully for a completed run; no repair (Recommended)” | R3, R5–R6; S3–S5 |
| Q-5 / Technical planning | Does the method time limit cover QUBO? | Cooperative all-stage deadline versus reads/sweeps only. Recommended common deadline. | “Yes; add cooperative deadline checks, reporting timeout and the available result (Recommended)” | R2, R4–R6; S2–S5 |
| Q-6 / Technical planning | Who chooses remaining APIs, report compatibility, standalone controls, cases, and budgets? | Agent decides within scope versus more user design review. | “Yes, delegate those details within this scope (Recommended)” | Delegated decisions D1–D4 below; all slices |

Delegated decisions:

- **D1 — integration:** extend the existing shared baseline API with `qubo`, two
  appended configuration fields, and a private adapter. Keep low-level default
  APIs usable; add only compatible QUBO variable/deadline metadata.
- **D2 — reporting:** retain valid allocation fields for feasible results only;
  retain raw candidates in method metadata. Introduce QUBO infeasible/timeout
  variants and CLI schema version 2; preserve classical result validation.
- **D3 — controls:** comparison uses prefixed work-count flags; standalone uses
  reads/sweeps/solver-seed/time-limit with the same defaults and shared solver.
  Neither CLI exposes a penalty override.
- **D4 — validation/budget:** reuse the converter and document its shortcuts;
  exact enumeration is limited to tiny fixtures of at most 10 QUBO bits
  (at most 1024 assignments each). Independently enumerate the saved sample's
  81 constrained choices for optimum 34; use ordinary default-budget annealing
  smoke runs without requiring feasibility/optimality. Deadline tests use a
  controlled clock, not sleeps. No experiment sweep, network, or hardware run.

Confirmed understanding: compare four methods by default using the unchanged
Selective-MCKP model, run existing classical annealing at fixed penalty 20.0,
preserve infeasible outcomes without repair, and apply cooperative per-method
deadlines. Both runners share accounting and defaults; help explains the
comparison arguments. The delegated details above complete the technical plan.
The user approved implementation of this agreement and its five-slice plan on
2026-12-06 by explicitly requesting “PLEASE IMPLEMENT THIS PLAN”.

## Acceptance criteria

| ID | Observable outcome | Verification method |
| --- | --- | --- |
| AC-1 | Existing QUBO implements the documented weighted/skip formulation, actual slack encoding/shortcut, objective sign and constant; fixed default 20 is preserved and its limitations demonstrated. | Independent energy checks for every assignment of bounded tiny fixtures, constrained/global-minimum enumeration, and explicit underpenalty witness. |
| AC-2 | QUBO has a cooperative all-stage deadline and truthful partial/no-candidate timeout accounting; unexpired low-level calls retain work-count/RNG behavior. | Controlled-clock stage/sweep tests, zero-sweep case, completed-sweep counts, finite data checks, and fixed-seed bounded repeatability. |
| AC-3 | Shared Python solving/comparison includes `qubo` by default; feasible/infeasible/error/timeout variants validate without weakening classical certificates or fallbacks. | Controlled solver candidates and errors, independent raw totals, method order, certificate regressions, exact/zero/unavailable reference metric tests. |
| AC-4 | Comparison CLI supports QUBO selection/settings, version 2 text/JSON reports and correct exits; all arguments have useful help. | Real subprocess smoke/help, controlled status/metric reports, JSON parsed with finite values, input hash/order/config assertions, and existing output-protection regressions. |
| AC-5 | Standalone uses shared fixed-20 solving and controls, retaining actual group details and truthful timeout/infeasibility reporting. | Controlled selections and injected shared results, argument propagation, subprocess sample, malformed/missing input, and exit tests. |
| AC-6 | Current API/readme documentation matches implementation and clearly separates exact validation, stochastic observations, and future quantum work. | Documentation/diff review, local links, and repository checks; no data, dependency, or lockfile change. |

No stochastic test requires profit 34, feasibility, or global optimality from a
fixed-seed annealing run. Exact references and enumeration provide those facts
independently. Timing assertions use nonnegative values and controlled-clock
events, not machine-dependent speed thresholds.

## Test-driven implementation plan

The plan below was approved before tests or implementation were created.
Observed results are recorded in the evidence section; expected assertions
remain independent of the implementation.

| Slice | AC IDs | Proposed tests | Inputs and independent expected assertions | Intended Red failure / existing coverage | Focused command |
| --- | --- | --- | --- | --- | --- |
| S1 | AC-1 | `tests/test_qubo.py::test_energy_matches_independent_slack_formula`, `test_unit_budget_shortcut_energy`, `test_tiny_global_minima_match_selective_optimum`, `test_fixed_default_can_have_infeasible_minimum`, `test_converted_variable_names` | Tiny example, weighted B=1–4, free/zero/duplicate/over-budget cases; enumerate <=1024 assignments per fixture. Assert explicit independent polynomial, slack coverage, every minimum's decoded feasibility/profit where sufficient, optimum 10, and -22 underpenalty witness. | Existing conversion may already pass energy/minimum cases: record coverage. Converted variable-name metadata is missing. Any mathematical failure must be diagnosed rather than weakening assertions. | `uv run --locked pytest tests/test_qubo.py -k 'energy or minima or default or variable_names'` |
| S2 | AC-2 | `tests/test_qubo.py::test_deadline_before_initialization`, `test_deadline_returns_current_candidate`, `test_zero_sweeps`, `test_unexpired_seeded_run_unchanged`, `test_invalid_deadline` | Fake monotonic clock expires before initialization, before first sweep, between sweeps, and at return. Assert TimeoutError/no candidate or actual binary current candidate, recomputed energy agreement, exact completed count, timed_out, and unchanged no-deadline versus future-deadline bits/energy. | Missing deadline keyword/result metadata. Zero-sweep and repeatability coverage may already pass. | `uv run --locked pytest tests/test_qubo.py -k 'deadline or sweeps or seeded'` |
| S3 | AC-2, AC-3 | `tests/test_baseline_qubo.py::test_shared_fixed_default_and_settings`, `test_candidate_accounting`, `test_stage_deadlines`, `test_execution_errors`; extend `tests/test_baselines.py` method/config/metric/validation cases | Stub candidate vectors include feasible `(2,1)`, all-skip, missing/multiple choices, over-budget, malformed binary/shape, and thrown errors. Assert fixed 20 independent of dataset profits, raw integer totals, null invalid metrics, no repairs/certificates/fallback, versions/source/timing stages, all-stage expiry, and four-method order. Preserve classical validator rejection cases. | `qubo`, work-count config fields, method adapter, infeasible variants, and deadline accounting are missing. | `uv run --locked pytest tests/test_baseline_qubo.py tests/test_baselines.py tests/test_baseline_highs.py tests/test_baseline_decomposition.py` |
| S4 | AC-4 | Extend `tests/test_baseline_cli.py`: `test_qubo_selection_and_default_comparison`, `test_qubo_report_variants`, `test_help_describes_every_argument`, `test_qubo_argument_validation`; update existing schema/order assertions | Sample subprocess and injected statuses; assert four-method default/order, `--method qubo` isolation, settings/seed/deadline mapping, schema 2, byte hash, valid JSON/raw diagnostics, explicit classical backend, null invalid gaps, exits 0/1/2. Help explains every existing/new option and default applicability. | Method/flags rejected; help descriptions missing; version/result-order contract still old. Publication tests remain valid existing coverage. | `uv run --locked pytest tests/test_baseline_cli.py` |
| S5 | AC-5 | Extend `tests/test_cli.py`: `test_standalone_uses_shared_qubo`, `test_standalone_controls`, `test_standalone_timeout_without_candidate`, `test_standalone_exit_codes`; adapt existing actual-selection cases | Assert same shared candidate/config as comparison, default fixed20 (including the tiny fixture previously using21), default/custom work counts, detailed actual raw group output, no invented choices on timeout, and filesystem/input errors. Sample smoke asserts workflow only. | Existing standalone computes a dynamic penalty, bypasses shared result handling, lacks controls, and does not return the common exit contract. | `uv run --locked pytest tests/test_cli.py tests/test_baseline_qubo.py tests/test_baseline_cli.py` |

For **S1**:

- [x] **Red:** Write independent formula/reference tests and names test first;
  record existing coverage versus genuine missing behavior.
- [x] **Green:** Add converted variable metadata; preserve converter behavior
  unless a real formulation defect requires a minimal in-scope correction.
- [x] **Refactor:** Centralize only test enumeration helpers if useful; rerun S1.

For **S2**:

- [x] **Red:** Write controlled-clock deadline tests before adding the API.
- [x] **Green:** Add the optional deadline and appended result diagnostics;
  retain the current non-timeout annealing algorithm and initialization.
- [x] **Refactor:** Keep deadline checks small and explicit; rerun S1–S2.

For **S3**:

- [x] **Red:** Add shared adapter/config/result/metric tests before integration.
- [x] **Green:** Implement `_baseline_qubo.py`, method dispatch, compatible
  configuration fields, QUBO-only validation variants, and metric integration.
- [x] **Refactor:** Share accounting inside the adapter; avoid importing the
  native MILP solver or upstream attribution as QUBO's execution backend.
  Rerun S1–S3 and all existing baseline backend/certificate tests.

For **S4**:

- [x] **Red:** Add CLI/help/report tests before changing the comparison script.
- [x] **Green:** Add arguments/descriptions, version 2, and QUBO text details;
  retain existing publication/preflight protections.
- [x] **Refactor:** Use existing report serializers; rerun S4 and S3 regressions.

For **S5**:

- [x] **Red:** Adapt reporting tests to control shared results and demonstrate
  the missing default/config/deadline/exit behavior independently.
- [x] **Green:** Replace standalone solving with the shared adapter call, expose
  agreed flags, and preserve detailed raw group rendering.
- [x] **Refactor:** Remove duplicated decoding/accounting from the script;
  rerun both CLI suites and affected shared solver tests.

Documentation/formatting-only work does not need a behavioral Red test:

- [x] Update `docs/api/qubo.md`, `docs/api/baselines.md`, `docs/api/cli.md`,
  `docs/api/selective-mckp.md` examples, `docs/api/README.md`, and `README.md`.
  Explain fixed penalties, bounded validation, statuses, metadata, deadlines,
  help/controls, schema migration, and future quantum scope; fix the stale
  `README.md#existing-examples-and-tests` link in the QUBO reference.
- [x] Update only implementation-status wording in `PROBLEM_STATEMENT.md`
  and `docs/WORKFLOW.md` if needed to reflect bounded QUBO validation. Preserve
  the mathematical research assumptions, conservative bound, and future goals.
- [x] After approval, establish the baseline with `uv sync --locked` and existing
  tests, then execute Red → Green → Refactor slices and record actual results.
- [x] Run required repository checks, review the final diff against all criteria,
  and return the actual task-changed file tree. No delegated review agent was
  requested; use and label self-review unless separately authorized.

## Verification evidence

Implementation was authorized on 2026-12-06. The implementation starting
snapshot is `/tmp/quresal-004-implementation-start.json`: the only pre-existing
working-tree entry was this untracked draft. Its approval, checklist and evidence
were updated here; there were no pre-existing code edits. No subagents were used.
All commands ran from the repository root.

### Setup and baseline

- `uv sync --locked` initially failed because its configured cache under
  `/home/genyonguyen/Data/uv` was read-only.
- `uv --cache-dir /tmp/quresal-004-uv-cache sync --locked` succeeded: resolved
  140 packages and checked 131 installed packages; no dependency/lock change.
- Initial baseline `.venv/bin/python -m pytest`: **251 passed in 8.88s**.
  Subsequent focused and full checks used locked uv with the writable cache.
- In the commands below, `uv run --locked ...` was prefixed by
  `UV_CACHE_DIR=/tmp/quresal-004-uv-cache`. This changes cache placement only;
  the final checks did not require a direct-venv fallback.

| Slice / AC IDs | Red command and observed intended failure | Green command and result | Refactor and regression results |
| --- | --- | --- | --- |
| S1 / AC-1 | `uv run --locked pytest tests/test_qubo.py -q`: **1 failed, 10 passed** after correcting test arithmetic; failure was missing `QuboModel.variable_names`. Independent formula, shortcut, minima and penalty-limit checks already passed. | Same command after adding names: **11 passed**. Existing converter/model preserved. | Ruff formatting; combined S1–S2 suite: **22 passed**. No behavioral formulation refactor needed. |
| S2 / AC-2 | `uv run --locked pytest tests/test_qubo.py -k 'deadline or sweeps or seeded' -q`: **11 failed**, for the missing deadline keyword/result metadata. | `uv run --locked pytest tests/test_qubo.py -q`: **22 passed**. | Formatting/import cleanup; combined solver/baseline regression run later passed **148 tests**. RNG ordering/schedule preserved. |
| S3 / AC-2, AC-3 | `uv run --locked pytest tests/test_baseline_qubo.py -q --tb=line`: **9 failed, 26 errors**, for missing config fields and the planned adapter module. | Combined QUBO/adapter suites: **57 passed**; adapter plus all baseline/backend regressions: combined **148 passed**. | Updated existing three-method test fixtures to provide a controlled fourth result, preserving all metric/certificate assertions. Self-review added a failing Boolean-index metadata test (**1 failed, 2 passed** focused); strict index/seed/deadline validation fixed it. Adapter suite then **38 passed**. |
| S4 / AC-4 | `uv run --locked pytest tests/test_baseline_cli.py -q --tb=line`: **7 failed, 19 passed** for absent method/help and old report version. | Same suite: **26 passed** after implementation and case-insensitive help normalization. | Keyword config construction and formatting; publication/preflight regressions retained. |
| S5 / AC-5 | `uv run --locked pytest tests/test_cli.py -q --tb=line`: **13 failed, 11 passed**, exposing dynamic penalty, absent shared method/controls/exit handling, and filesystem traceback. | `uv run --locked pytest tests/test_cli.py tests/test_baseline_qubo.py tests/test_baseline_cli.py -q`: **85 passed** before the three additional self-review adapter tests. | Removed standalone decoding/global accounting; retained detailed rendering from shared diagnostics. Matched-seed subprocess comparison confirms the same raw candidate in both commands. |

S1's first test attempt also exposed NumPy int8 overflow in the independent test
arithmetic (**5 failed, 6 passed**). Converting the test's allocation coefficients
to ordinary Python integers removed the harness error without changing any
expected energy. That overflow is not counted as implementation Red evidence.
S4's first Green attempt had **1 failed, 25 passed** because its help assertion
was case-sensitive (`positive` versus `Positive`); normalizing case preserved the
semantic assertion. Ruff found long help strings/import ordering; formatting
was corrected without changing argument behavior.

| Criterion | Test, command, or artifact | Observed result |
| --- | --- | --- |
| AC-1 | `test_energy_matches_independent_slack_formula`, `test_unit_budget_shortcut_energy`, `test_tiny_global_minima_match_selective_optimum`, `test_fixed_default_can_have_infeasible_minimum`, `test_converted_variable_names` | Exhaustive checks passed, <=1024 assignments per fixture; tiny optimum10 and infeasible minimum -22 verified without annealing assumptions. |
| AC-2 | Low-level before-init/after-init/between-sweep/return deadline tests, zero-sweep/seeded tests; `test_stage_deadlines`, `test_annealing_expiry_without_candidate`, `test_timeout_keeps_infeasible_candidate` | Passed; whole-method timing includes final validation and available candidates survive timeout. |
| AC-3 | Adapter raw/status/config/source/finite checks; comparison metrics and all classical incumbent/certificate/backend tests | Passed; invalid profit is excluded from gaps; QUBO never claims a certificate or uses a fabricated fallback. |
| AC-4 | Comparison CLI schema/order/settings/help/variants and existing hash/publication/preflight tests | Passed; version2 emitted; completed infeasible/timeout exit0, execution error1, invalid input/conflict2. |
| AC-5 | Standalone controlled choices/settings/termination/input tests and `test_standalone_matches_comparison` | Passed; fixed20, actual group details retained, no candidate is invented, same seeded raw candidate across commands. |
| AC-6 | API/readme/research-status updates, self-review, local-link and dependency/data hash audit, full gates | Passed; all local Markdown links resolve, new-file whitespace is clean, manifests/lockfile and saved dataset/provenance hashes match the starting snapshot. |
| Existing exact reference | Unchanged `tests/test_baseline_highs.py::test_saved_sample_exact` enumerates all 3**4=81 original selective choices and compares with full-instance HiGHS. | Passed; exact optimum34. This does not require annealing to achieve34. |

### Final gates and review

| Repository check | Observed result |
| --- | --- |
| `uv sync --locked` | Default cache blocked; writable-cache locked sync passed, no manifest/lock change. |
| `uv run --locked pytest` | **330 passed in 12.79s** after all self-review corrections. |
| `uv run --locked ruff check .` | **All checks passed**. |
| `uv run --locked ruff format --check .` | **40 files already formatted**. |
| `git diff --check` | **Passed**; new/untracked files also checked without whitespace diagnostics. |

Review: **Self-review**, not separate-agent review. Checked the actual tracked
and untracked diff against R1–R6 and AC-1–AC-6. Preserved model/converter math,
classical certificate/fallback rules, publication guards, default seed trajectory,
and explicit fixed-penalty limitations. Added strict rejection for Boolean raw
selection indices discovered during review; existing native-attribution isolation
and backend-expiry cases were recorded as passing coverage. All local Markdown links resolve. Manifest, lockfile and saved dataset/provenance
hashes match the implementation starting snapshot. Final gates passed; no
unresolved in-scope finding remains. The actual 21-file change inventory is
recorded in `/tmp/quresal-004-changed-files.json`. The pre-existing draft is
listed as modified relative to the implementation checkpoint, although Git
still lists it as untracked. Documentation-only final evidence/status edits
were whitespace-checked without repeating behavioral tests.

## Completion and limitations

All AC-1–AC-6 are satisfied; status is **Accepted**. User acceptance was
recorded on 2026-12-06. Fixed penalty20 can admit infeasible global minima,
and annealing can return infeasible/suboptimal samples even with a sufficient
penalty. Cooperative deadlines can overrun in-flight work; dense QUBO memory is
not bounded by a dataset-size cap. Bounded exact checks do not imply universal
numerical correctness or quantum advantage. Schema version2 is an intentional
external report-contract change. No QAOA, penalty tuning, repair, experimental
sweeps, dependency upgrades or dataset changes are included.

### Final closeout audit — 2026-12-06

- Recorded the user's acceptance and reviewed AC-1–AC-6, the completed TDD
  checklists, implementation evidence, documentation, and recorded limitations.
  No unfinished in-scope task or unresolved finding remains.
- Closeout changes only this spec's acceptance/status and audit record. All
  earlier implementation, test, documentation, dependency, and dataset files
  are preserved. The closeout starting status and hashes are recorded in
  `/tmp/quresal-004-closeout-start.json`; the original implementation inventory
  remains in `/tmp/quresal-004-changed-files.json`.
- Retained the implementation's **330 passing tests**, clean Ruff lint/format
  checks, and documented writable uv cache. Behavioral checks were not rerun
  for this documentation-only closeout; no behavior changed.
- Closeout verification passed: starting-file hashes confirm only this spec
  changed; all local Markdown links resolve; `git diff --check` is clean, and
  this untracked spec was separately checked without whitespace diagnostics.
