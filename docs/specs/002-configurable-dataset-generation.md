# Configurable Selective-MCKP dataset generation

- Status: Accepted
- Spec ID: 002
- Approval: User explicitly requested “PLEASE IMPLEMENT THIS PLAN” in chat on
  2026-12-03, approving spec 002 and the implementation plan.
- Acceptance: User accepted `002-configurable-dataset-generation.md` and
  requested the finishing works in chat on 2026-12-06.
- Clarification: Resolved; remaining technical details explicitly delegated.

## Goal

Provide one convenient command that downloads the pinned upstream generator,
prepares and reuses an isolated environment, and saves one configurable
Selective-MCKP instance together with its provenance. Users choose all six
generation parameters; omitted values reproduce the existing sample settings.

## Context read before drafting

- [Problem statement](../../PROBLEM_STATEMENT.md), sections 2, 2.1, 3.1,
  and 4.3: released generator, `[profit, cost]`, explicit skips, initial sample.
- [API index](../api/README.md), [Selective-MCKP API](../api/selective-mckp.md),
  [solver CLI](../api/cli.md), [workflow](../WORKFLOW.md), and [template](TEMPLATE.md).
- `src/quresal/selective_mckp.py`: `SelectiveMckpData`,
  `load_selective_mckp_data`, `SelectiveMckpModel`, `build_selective_mckp_model`.
- `scripts/solve_allocation.py`, `tests/test_selective_mckp.py`,
  `tests/test_cli.py`, `pyproject.toml`, `README.md`, [data instructions](../../data/README.md),
  and both saved `selective_mckp_4x2` JSON files.
- [Spec 001](001-selective-mckp-dataset-workflow.md), now Accepted;
  generation automation was explicitly outside that change.
- Upstream `generate_instance`, `_draw_items`, `InstanceModel`,
  `CorrelationKind`, `GENERATOR_VERSION` in the previously retrieved,
  unmodified generator/schema under `/tmp/quresal-upstream/code/instances/`.
  Their source hashes and pinned commit are recorded in the saved provenance.

At drafting time, upstream generation and provenance creation required manual
commands. The solver imports saved JSON but does not retrieve/generate data.
Pydantic is not a project dependency. There is no generation command or
persistent generation cache. Current API docs correctly describe that boundary.
The research target additionally includes HLD/QAOA and solver evaluation;
this change only automates data preparation.

At the original drafting checkpoint, the starting tree was already dirty from earlier work in this chat and user edits.
All of it is pre-existing for this feature. Full path/hash inventory and status
were saved before this draft in `/tmp/quresal-002-starting-files.json` and
`/tmp/quresal-002-starting-status.txt`. Preserve those changes, the saved sample,
and spec 001; distinguish this feature's changes in the final inventory.

Implementation checkpoint (2026-12-03): working tree is clean at commit
`8da0ad7`. Starting tracked-file hashes are recorded in
`/tmp/quresal-002-implementation-start.json`; the earlier inventory above is
historical. Spec 001 is now Accepted. No prior edits belong to this implementation.

## Requirements and examples

### Command contract

Add `scripts/generate_dataset.py`, using Python's standard library in the
launcher. It exposes `main(argv: list[str] | None = None) -> int`; direct
execution exits with that return code. Keep implementation helpers private.
Do not add a package-level API or installed console entry point.

| Option | Meaning | Default / validation |
| --- | --- | --- |
| `--groups` | Upstream `N` | 4; positive integer |
| `--options` | Upstream `M`, excluding synthetic skips | 2; positive integer |
| `--amplitude` | Upstream `R` | 10; integer > 1 |
| `--correlation` | Profit/cost family | `uncorrelated`; one of the four families below |
| `--budget-factor` | Upstream `f` | 0.5; positive finite float |
| `--seed` | Upstream generation seed | 7; nonnegative integer |
| `--output-dir` | Destination for both files | Repository-root `data/`, independent of launch directory |
| `--cache-dir` | Source/environment cache | `$XDG_CACHE_HOME/quresal/dataset-generator` if XDG_CACHE_HOME is absolute; otherwise `~/.cache/quresal/dataset-generator` |
| `--overwrite` | Replace outputs for the same settings | False |

Accept `uncorrelated`, `weakly`, `strongly`, and `inversely_strongly`, as
implemented by this upstream generator. No direct `B` override: upstream
computes it from generated costs and `f`. Pass every parameter explicitly,
including `R`; do not inherit upstream's different default amplitude of 1000.
No silent clamping, rounding of integer inputs, or change to the random algorithm.
The instance seed is distinct from the solver's annealing seed.

Examples, from the repository root:

```bash
python scripts/generate_dataset.py
python scripts/generate_dataset.py --groups 5 --options 3 --amplitude 20 --correlation weakly --budget-factor 0.25 --seed 42
python scripts/generate_dataset.py --output-dir data/experiments --cache-dir /tmp/quresal-generator-cache --overwrite
```

User-supplied relative output/cache paths resolve against the launch directory.
Create missing destination directories after validation. Generated basename:

```text
selective_mckp_N{N}_M{M}_R{R}_{correlation}_f{str(float(f))}_seed{seed}
```

Use `.json` for the dataset and `.provenance.json` for its sidecar. Default:
`selective_mckp_N4_M2_R10_uncorrelated_f0.5_seed7.json`. Equivalent float spellings
such as `0.50` and `0.5` produce the same name. Include all six settings to
avoid collisions between differently configured datasets. Do not rename the
existing shorter-named sample or overwrite it as a side effect of default runs.

Print final absolute dataset/provenance paths plus `N`, `M`, and generated `B`
on success. Setup progress goes to stderr. Exit 0 for success, 2 for invalid
arguments or existing output conflicts, and 1 for download/setup/generation/
write failures, with a concise actionable stderr message. `--help`, argument
validation, and existing-output checks do not download/install anything.

### Pinned retrieval and cached environment

Use exactly the source/release already agreed for this project:

- Repository `https://github.com/jkrajniak/knapsack-hld`, release `v1.1.2`.
- Commit `c1764180c027f7e24ae8b134c01b96b15bc291df`.
- Retrieve only `code/instances/generator.py` and `code/instances/schema.py`
  from `raw.githubusercontent.com` URLs containing that commit. No Git clone,
  moving branch, release selector, or locally rewritten generator.
- Pin the two expected SHA-256 hashes in the launcher, using the values already
  recorded in the existing provenance. Verify downloaded bytes before publishing
  to cache, and verify cached source bytes before every execution. Do not rely
  on a hash supplied by the download itself or by the output sidecar.
- Download through stdlib `urllib.request` with a 30-second per-request timeout.
  Fetch missing or mismatched cached sources again; if verification/retrieval
  fails, do not execute them and do not write output files.

Within the selected cache, use a versioned subdirectory for this commit and
runtime recipe: Python **3.13.5**, NumPy **2.5.4**, Pydantic **2.14.4**, matching
the saved sample's generation environment. Keep upstream `instances/` sources
separate from `.venv/`. Cache identity includes all these pins so later recipes
cannot accidentally reuse an incompatible environment.

On a cache miss, require `uv` on PATH and automatically create the isolated
environment with `uv venv --python 3.13.5`, then install the two pinned packages
with `uv pip install --python <cached interpreter>`. Let uv obtain the pinned
Python when needed. Set its cache/Python-download directories beneath the
selected tool cache, leaving project dependencies, lockfile, caller environment,
and global package installation unchanged. Use argument lists and `shell=False`.

Before reuse, probe the cached interpreter for the pinned Python/NumPy/Pydantic
versions. A missing, incomplete, or mismatched environment is rebuilt within
the tool-owned recipe directory. A complete valid cache performs no downloads,
package resolution, or uv calls; it works offline even when uv is not on PATH.
No local-checkout mode or cache-management CLI is needed in this change.

### Generation and provenance

Run the cached interpreter in an isolated subprocess (`-I -c` with a small
worker), explicitly adding the verified source directory to its import path.
Pass parameters as JSON in an argument; do not interpolate them into executable
code. Import the unmodified upstream `generate_instance` and call it with all
six selected parameters. The worker returns the serialized instance and actual
Python/NumPy/Pydantic versions. The launcher need not import Qiskit or Pydantic.

Preserve the upstream JSON schema, original group/option ordering, and
`[profit, cost]` coefficients. Serialize using the exact existing recipe:
`instance.model_dump_json(indent=2) + "\n"`, UTF-8. Do not add skips,
rescale coefficients, recompute `B`, solve the instance, or alter upstream
`generator_version` (`0.1.0`, distinct from release `v1.1.2`).

Write a sidecar with the same keys/semantics as the existing provenance:
`repository`, `release`, `commit`, `parameters` (all six settings),
`generator_version`, `runtime` (actual Python/NumPy/Pydantic), `source_sha256`,
`sample_sha256`, and `serialization`. The sample checksum covers the exact
serialized dataset bytes; source hashes cover the verified cached upstream bytes.
Serialize the sidecar as `json.dumps(..., indent=2) + "\n"`, UTF-8.

Validate arguments and check both destination paths before setup. If either
already exists and `--overwrite` is absent, refuse the operation and preserve
both files. Prepare complete dataset/sidecar bytes before touching destinations;
stage files in the destination directory. Recheck conflicts at publication and
use exclusive creation when replacement is disallowed. Under `--overwrite`,
replace the pair only after successful setup/generation and staging.
On an ordinary caught write failure, remove newly created partial outputs or
restore previous output files using temporary backups. Clean up staging files.
Do not promise atomic replacement of two paths across power loss/process kill.
Concurrent writers sharing an output name or cache recipe are outside scope.

## Non-goals

- Batch generation, sweeps, multiple seeds per invocation, direct budget
  overrides, arbitrary upstream revisions, compressed files, or new families.
- QUBO/annealer changes, allocation execution, QAOA, HLD, or solver benchmarks.
- Adding project dependencies, modifying `uv.lock`, vendoring the upstream
  repository, or overwriting the existing checked-in sample during verification.
- Distributed cache locking, concurrent writers, or crash-atomic paired writes.

## Clarifications and decisions

| ID / stage | Question | Options / tradeoff | Actual user answer and resulting decision | Affected work |
| --- | --- | --- | --- | --- |
| Q-1 / Intent | How to obtain generator/dependencies? | Automatic cached setup versus existing checkout/environment. | “Automatically download the pinned generator and cache an isolated environment (Recommended)”. | AC-2, S2 |
| Q-2 / Intent | How many instances per run? | Single pair versus batches/sweeps. | “One dataset and provenance pair, with all six settings configurable (Recommended)”. | AC-1, AC-3, S1/S3 |
| Q-3 / Intent | Where/name/overwrite? | Explicit filename versus generated name/directory. | “Make the output path default at the current `data` directory, the file name is generated; overwrite only with --overwrite.” | AC-1, AC-4, S1/S4 |
| Q-4 / Technical planning | Defaults or six required options? | Sample defaults versus explicit settings every time. | “Use the existing sample settings as defaults (Recommended)”. | AC-1, S1 |
| Q-5 / Technical planning | Which default `data/`? | Repository data versus launch-directory data. | “This repository’s data/ directory, regardless of launch location (Recommended)”. | AC-1, S1/S4 |
| Q-6 / Technical planning | Who chooses remaining implementation details? | Agent chooses documented details versus further user review of each choice. | “Choose sensible details and document them in the draft spec (Recommended)”. | Remaining CLI, naming, cache/verification, failure handling; S1–S4 |
| Q-7 / Approval | Implementation authorization | Existing spec and complete four-slice plan. | User: “PLEASE IMPLEMENT THIS PLAN” on 2026-12-03. Spec and implementation plan approved. | AC-1–AC-5, S1–S4 |

Under Q-6 delegation, this draft selects the exact options, full-parameter
filename, XDG/home cache with override, hash-verified immutable source retrieval,
pinned isolated runtime, offline reuse, existing provenance schema, and staged
paired-output handling described above. No pending intent/design question remains.

Confirmed understanding: one command automatically prepares and reuses the
released generator, accepts all six settings with sample defaults, and creates
one faithfully generated dataset/provenance pair under repository `data/` by
default. Names are generated; replacement requires `--overwrite`. The solver
and project dependency graph remain unchanged. The user subsequently approved
this agreement and explicitly requested implementation on 2026-12-03.

## Acceptance criteria

| ID | Observable outcome | Verification method |
| --- | --- | --- |
| AC-1 | Defaults/options/validation, generated names, and output-path resolution match the contract, including execution from another directory. | Parameterized parser/path tests and CLI help/invalid-input tests; no setup calls for invalid/colliding requests. |
| AC-2 | Cold setup downloads only verified pinned sources and creates the isolated pinned runtime; valid warm cache is reused offline; invalid sources/environment cannot be silently reused. | Mocked retrieval/subprocess/cache tests plus actual cold/warm generation smoke checks in a disposable cache. |
| AC-3 | Exactly one upstream instance and matching provenance are emitted; defaults reproduce the current saved sample bytes, and custom settings reach the upstream generator. | Independent checksum/schema checks; exact comparison to existing sample; real custom-parameter smoke runs, including all four correlations. |
| AC-4 | Both output paths are protected unless `--overwrite`; preflight/setup/generation/write errors do not leave a new partial pair or damage previous outputs under caught failures. | Existing-file/sidecar-only/overwrite tests and injected first/second publication failures, checked against independently fixed old/new bytes. |
| AC-5 | Generated data loads through the existing API and solver workflow; docs cover invocation/setup/cache/offline behavior and limitations; project dependencies and prior examples are preserved. | Loader/solver smoke run, existing regression suite, API/docs review, required checks, dependency-manifest/lockfile comparison. |

Resource scope: generate small validation instances only (`N=3..5`, `M=2..3`,
`R=10..20`, fixed seeds 7/42); no benchmark sweep or solver-quality assessment.
Script accepts the documented upstream-valid parameters without imposing a
QAOA-size limit. First setup requires network/uv and may download Python.

## Test-driven implementation plan

The following was the approved proposal. Tests were added and executed only
after the implementation request; observed evidence is recorded below.
Use `tests/test_generate_dataset.py` for script-level tests, loading the script
with `importlib` as the existing CLI tests do. Helpers remain private. Tests
must not fetch packages, require a real cache, or use the network by default.
Use temporary paths and dependency fakes for download/subprocess boundaries;
label those as orchestration tests, not proof of upstream generation.

| Slice | AC IDs | Proposed tests | Inputs and independent expected assertions | Intended Red | Focused command |
| --- | --- | --- | --- | --- | --- |
| S1 | AC-1 | `test_defaults_and_generated_paths`, `test_custom_parameters`, `test_invalid_parameters`, `test_help_needs_no_setup` | Defaults yield the exact basename above; f=0.50 normalizes to f0.5; launch from tmp still defaults to repository data; explicit relative paths use cwd; invalid N/M/R/f/seed/family rejected before setup. | Missing script/parser/path helpers and CLI. | `uv run --locked pytest tests/test_generate_dataset.py -k 'defaults or parameters or help'` |
| S2 | AC-2 | `test_cold_cache_setup`, `test_warm_cache_is_offline`, `test_corrupt_source_is_refetched`, `test_hash_mismatch_never_executes`, `test_incomplete_environment_rebuilds`, `test_setup_failure_preserves_outputs` | Independently hashed fixture source bytes and recorded subprocess calls verify immutable URLs, both hashes, pinned uv arguments and cache paths; warm cache raises if network/uv called; wrong source or runtime fails/rebuilds as specified. | Missing retrieval/cache/environment orchestration. | `uv run --locked pytest tests/test_generate_dataset.py -k 'cache or source or environment or setup'` |
| S3 | AC-3 | `test_generation_worker_and_provenance`, `test_default_pair_matches_saved_sample`, `test_custom_settings_forwarded` | Controlled worker response uses the existing sample JSON; expected six parameters, complete sidecar keys/runtime/source/sample hashes and newline/UTF-8 bytes asserted independently. Probe subprocess arguments instead of deriving expected values from launcher helpers. | Missing worker invocation, serialization, and provenance creation. | `uv run --locked pytest tests/test_generate_dataset.py -k 'generation or provenance or saved_sample or forwarded'` |
| S4 | AC-4, AC-5 | `test_existing_outputs_require_overwrite`, `test_sidecar_only_collision`, `test_overwrite_replaces_pair`, `test_publication_failure_restores_pair`, `test_generator_cli_failure_codes` | Temporary absent/existing pairs, deterministic old/new bytes, source/setup/generation failure fakes, and injected first/second write failures. Assert exit codes, no damage/partial pair, temporary-file cleanup, and actual printed paths. | Missing collision protection/rollback or full CLI wiring. | `uv run --locked pytest tests/test_generate_dataset.py` |

For S1:

- [x] **Red:** Add parser/path/CLI tests before implementing the script.
- [x] **Green:** Add stdlib launcher, defaults, validation, generated paths and help.
- [x] **Refactor:** Centralize parameter/name handling if useful; rerun S1.

For S2:

- [x] **Red:** Add source-integrity/cache/uv tests before setup orchestration.
- [x] **Green:** Implement verified two-file downloads, recipe cache, isolated
  runtime creation/probing, and warm offline reuse.
- [x] **Refactor:** Separate retrieval/probing subprocess boundaries if useful;
  rerun S1/S2 and retain ordinary failure messages.

For S3:

- [x] **Red:** Add worker/sidecar tests before generation/persistence logic.
- [x] **Green:** Call the unmodified upstream generator in its interpreter,
  serialize output and complete provenance using actual runtime/hash evidence.
- [x] **Refactor:** Separate worker payload parsing from sidecar assembly if
  useful; rerun S1–S3. No random-generator rewrite.

For S4:

- [x] **Red:** Add collision/overwrite/failure tests before publication handling.
- [x] **Green:** Add preflight, staged writes, exclusive no-overwrite creation,
  ordinary-failure rollback and CLI exit/reporting.
- [x] **Refactor:** Consolidate cleanup if useful; rerun generation tests and
  existing loader/solver regressions. Keep valid expected assertions unchanged.

Then perform real integration checks (network is unsuitable for mandatory unit
tests, so record these explicitly rather than hiding a skip):

- [x] Generate defaults with a fresh disposable `--cache-dir` and `--output-dir`;
  compare dataset bytes with the existing saved sample and independently check
  both source hashes, runtime pins, provenance fields, and dataset checksum.
- [x] Reuse that cache with network/uv access made unavailable in a controlled
  integration invocation; verify matching dataset/provenance and no setup calls.
- [x] Generate small custom instances for all four correlation families and
  verify dimensions, original positive integer coefficients within R, original
  budget formula, selected metadata and checksums; load through
  `load_selective_mckp_data` and run the existing solver on one generated sample.
- [x] Record the initial sandbox DNS failure; repeat the actual cold setup with
  approved network access. Both real cold/warm checks completed successfully.

Documentation/verification work (no behavioral Red required):

- [x] Update `README.md` and `data/README.md` with the convenient generation
  command, default names, configurable settings, cache setup/reuse and errors.
- [x] Add `docs/api/generation.md`, link it from the API index, and clarify the
  boundary between generation and the unchanged loader/solver CLI.
- [x] Run `uv sync --locked`, all repository gates, and task-only diff review.
  Use/disclose the documented venv fallback if uv/cache/network is blocked.
- [x] Record observed Red/Green/refactor outcomes, AC evidence, self-review or
  separate-review results, and final task-only A/M/D/R file tree.

## Verification evidence

Implementation started from a clean tree at `8da0ad7`. Baseline command
`.venv/bin/python -m pytest` passed **80 tests** in 5.17s. Initial
`uv sync --locked` could not write the configured cache; retrying with
`UV_CACHE_DIR=/tmp/quresal-002-project-uv` hit sandbox DNS restrictions.
Baseline/TDD therefore used the repository-authorized existing-venv fallback.
A later network-enabled locked sync succeeded; final gates used uv.

All four slices used the actual focused command
`.venv/bin/python -m pytest tests/test_generate_dataset.py -q`.
Red logs are `/tmp/quresal-002-s1-red.log` through
`/tmp/quresal-002-s4-red.log`; these are implementation-session artifacts.

| Slice / AC IDs | Observed Red | Observed Green | Refactor / regression |
| --- | --- | --- | --- |
| S1 / AC-1 | 20 setup errors: missing proposed `scripts/generate_dataset.py` (`FileNotFoundError`), the intended missing interface. | 20 passed after launcher/parser/path implementation. | No behavioral refactor needed; later slices retain all 20 cases. |
| S2 / AC-2 | 10 failed, 20 passed: missing pinned constants/cache helpers. | 30 passed after verified retrieval and runtime orchestration. | Formatting and import cleanup; 30 passed. |
| S3 / AC-3 | 7 failed, 30 passed: missing `_WORKER`/`_generate_pair`. | 37 passed, including real worker execution against controlled import fixtures. | Separated worker execution from provenance assembly; formatting; 37 passed. |
| S4 / AC-4, AC-5 | 22 failed, 37 passed: missing publication and full `main` orchestration. | 59 passed after staged publication, exclusive creation, rollback, and CLI wiring. | Review tests found a setup `FileExistsError` incorrectly returned 2 (1 failed, 63 passed). Added a private output-conflict exception; 66 passed with additional backup-staging coverage. |

Additional review tests cover broken-symlink conflicts, standalone help/invalid
arguments from another launch directory, and preservation of recovery backups
when a persistent filesystem error also prevents restoration. Those cases
already passed where behavior existed; no artificial Red was manufactured.
Existing assertions were retained. Unit tests use no network or package setup.
The controlled worker and mocked saved-sample response tests establish worker
and launcher orchestration, not actual upstream generation.

### Real generation and integration

Cold-cache command (fresh cache/output paths beneath `/tmp`):

```bash
.venv/bin/python scripts/generate_dataset.py --cache-dir /tmp/quresal-002-integration/cache --output-dir /tmp/quresal-002-integration/cold
```

The initial sandbox invocation returned 1 for DNS failure and wrote no outputs.
The network-enabled retry downloaded both immutable sources, verified their
hashes, created the pinned environment, generated `N=4`, `M=2`, `B=10`, and
returned 0. Both dataset and provenance bytes exactly match the checked-in
pair. Dataset SHA-256 is
`54865813dd763cd0884cec0db3ee0bed3fc5982641878569f194725e8bca8a6f`.

Integration verification ran:

```bash
.venv/bin/python /tmp/quresal-002-integration/verify.py
```

The verifier independently compared source hashes with saved provenance,
compared both default files byte-for-byte, and then set `PATH` empty and
replaced retrieval/uv lookup with functions that raise. The actual cached
interpreter still generated identical bytes in `warm/`, with no retrieval or
uv lookup. All checks passed. Output is recorded in
`/tmp/quresal-002-integration/verification.log`.

For each of the four supported correlations, the verifier called the real
launcher with `N=5`, `M=3`, `R=20`, `f=0.25`, `seed=42` and the same warm cache.
Observed budgets were 14 for uncorrelated/weakly/strongly and 16 for
inversely_strongly. All dimensions, positive integer coefficient bounds,
original budget formula, six parameters, runtime/source metadata, and dataset
checksums passed independent checks. Every generated instance loaded through
`load_selective_mckp_data`.

The generated default also ran through the unchanged solver CLI from a foreign
launch directory with exit 0 and expected dimensions, budget, method, and raw
totals fields. Output is `/tmp/quresal-002-integration/solver-output.txt`.
This is workflow evidence, not a heuristic feasibility or optimality guarantee.
No checked-in sample was replaced and no benchmark sweep was run.

| Criterion | Observed evidence | Result |
| --- | --- | --- |
| AC-1 | Parser/default/custom/XDG/invalid/help tests, foreign cwd paths, standalone CLI checks. | Satisfied |
| AC-2 | Cold/warm/corrupt/hash-mismatch/runtime-rebuild/setup tests plus actual verified cold setup and offline warm generation. | Satisfied |
| AC-3 | Worker/forwarding/provenance tests, exact default pair reproduction, four real custom correlations and independent checks. | Satisfied |
| AC-4 | Dataset/sidecar-only conflicts; absent/complete/one-file overwrite states; first/second publication and data/backup staging failures; exclusive creation and rollback tests. | Satisfied |
| AC-5 | Actual loader/solver integration; updated root/data/API docs; full regression gates; hashes confirm dependency manifests, saved pair, and spec 001 unchanged. | Satisfied |

Final uv commands used `UV_CACHE_DIR=/tmp/quresal-002-project-uv` to avoid
the read-only configured cache. Locked sync was network-enabled; final test,
lint, and formatting runs completed in the normal sandbox.

| Repository check | Observed result |
| --- | --- |
| `uv sync --locked` | Passed with the cache override; only the local editable project was rebuilt. No dependency or lockfile changes. |
| `uv run --locked pytest` | 146 passed in 5.62s (80 existing + 66 generation cases). |
| `uv run --locked ruff check .` | Passed. |
| `uv run --locked ruff format --check .` | Passed; 26 files already formatted. |
| `git diff --check` | Passed. New files were also checked against `/dev/null`; no whitespace diagnostics. |

Relative Markdown file links resolve. Starting-hash comparison confirms
`pyproject.toml`, `uv.lock`, the checked-in sample/provenance, and spec 001
are unchanged. Final status/diff inventory contains only the seven files below.

Review: **self-review**, no separate reviewer/agent used. Reviewed CLI and
cache boundaries, provenance byte fidelity, output protection/recovery, docs,
and the actual tracked diff plus new files against AC-1–AC-5. The setup-error
exit-code finding was fixed and verified. No unresolved findings.

## Acceptance closeout — 2026-12-06

The user accepted this spec and requested the finishing works in chat on
2026-12-06. No requirement, public contract, generation setting or validation
budget changed during closeout.

The starting state was saved to `/tmp/quresal-002-acceptance-start.json` with
tracked/untracked file hashes, commit and working-tree status. The spec 003
acceptance record and package-docstring correction were pre-existing changes
and remain untouched. This closeout changes only this spec to record acceptance
and review evidence; no behavioral Red/Green cycle is needed.

A separate read-only agent reviewed this spec, `scripts/generate_dataset.py`,
the generation tests, current API/root/data documentation and workflow. No
actionable finding or unresolved in-scope blocker remained. This is a separate
closeout review; the original implementation self-review above is historical.

The immediately preceding spec 003 closeout verified the current repository
with Python 3.13.5: locked dependency sync passed, **251 tests passed in 8.54s**,
lint passed and all 36 checked files were already formatted. File-hash comparison
confirmed that subsequent changes consist only of spec acceptance records and
the package docstring. These passing checks are reused rather than repeating
unchanged behavior. The exact commands and results are recorded in
[spec 003's acceptance closeout](003-classical-baseline-algorithms.md#acceptance-closeout--2026-12-06).
This spec's relative file links resolve and `git diff --check` passes.

Original temporary cold/warm integration artifacts are absent in this session.
The real generation results recorded above remain historical evidence and
were not re-executed during this documentation-only closeout. No network setup
or additional generation/experiment budget was used.

## Completion and limitations

Status **Accepted**; AC-1–AC-5 are satisfied. The user accepted this spec in
chat on 2026-12-06.
Cold setup requires network/uv and obtainable pinned runtime packages; a valid
cache works offline. Concurrent writers and crash-atomic two-file publication
remain outside scope. Persistent filesystem errors can prevent rollback; in
that case recovery backups are retained and identified in the error message.
Generation makes no solver-quality claim and does not implement HLD or QAOA.

Task-only repository inventory, compared with the clean implementation start:

```text
quresal/
├── README.md                                      [M]
├── data/
│   └── README.md                                  [M]
├── docs/
│   ├── api/
│   │   ├── README.md                              [M]
│   │   └── generation.md                          [A]
│   └── specs/
│       └── 002-configurable-dataset-generation.md [M]
├── scripts/
│   └── generate_dataset.py                        [A]
└── tests/
    └── test_generate_dataset.py                   [A]
```
