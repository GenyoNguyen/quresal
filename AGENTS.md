# Quresal agent instructions

## Project context

The target is static Selective-MCKP allocation, as defined in
`PROBLEM_STATEMENT.md`. The Python implementation supports Selective-MCKP
generation/loading, weighted choices, sufficient-penalty QUBO, Ising conversion,
noisy local FakeKingston QAOA, and classical
HiGHS/HLD/partition-optimal baselines. RAM datasets and compatibility are removed.
Hardware execution and broader experimental/numerical guarantees remain unimplemented;
use spec 005 for observed QAOA verification and resource acceptance.

## Start every feature or behavior change with context

Before drafting a spec:

1. Read `PROBLEM_STATEMENT.md` and `docs/api/README.md`.
2. Follow the API index to read the corresponding module, data-format, or CLI
   documentation for the requested change. If the feature has no API yet, read
   the nearest integration points and record the missing capability.
3. Inspect the relevant implementation, tests, datasets, and existing specs.
   Code and tests establish current behavior; the problem statement establishes
   the research target. Describe gaps explicitly. Verify and correct stale API
   docs rather than silently treating them as implemented behavior.
4. Follow `docs/WORKFLOW.md` and use `docs/specs/TEMPLATE.md`.

## Clarification during drafting and planning

- During spec drafting, ask the user about every unclear aspect of their intent:
  goals, expected behavior, inputs/outputs, examples, scope, constraints, and
  success criteria. Read available context first, but do not fill gaps in intent
  with assumptions or silently adopt a recommendation.
- During technical planning, use the same clarification loop for unresolved
  design choices: API contracts, data formats, architecture/integration boundaries,
  compatibility and migration, dependencies, mathematical formulation, solver
  choices, TDD cases and expected outcomes, and experiment/resource budgets.
  Investigate technical facts in the code/docs first; bring unresolved choices
  to the user with understandable options, tradeoffs, and a recommendation.
- Ask focused questions in manageable batches and follow up on incomplete,
  conflicting, or newly ambiguous answers. There is no fixed limit on the total
  number of questions or rounds in either stage. Continue until the intended
  behavior and technical plan are clear; avoid repeating questions already
  answered by the user or established context.
- Wait for answers before settling dependent requirements, tests, or design.
  Silence, elapsed time, approval of unrelated work, or permission to skip the
  spec checkpoint is not an answer. Continue independent research if useful.
  If the user explicitly delegates a choice, make it within that delegation and
  record the decision; do not infer delegation merely from an implementation request.
- Keep a question/decision log in the spec with the stage, actual user answers
  or explicit delegation, and affected requirements/TDD slices. A provisional
  `Draft` may contain pending questions, but must not be presented as ready for
  approval or implemented while intent or technical decisions remain unresolved.
  Summarize the clarified intent and technical agreement before requesting approval.
- Mechanical choices already assigned to the agent, such as the spec filename,
  and implementation details fully determined by the agreement remain autonomous.

## Specs and autonomy

- For a new feature or behavior change, draft a spec first. Choose its filename
  yourself: `docs/specs/NNN-short-kebab-case-title.md`, using the next unused
  three-digit number. Do not ask the user to supply a filename. For a continuation,
  use the existing spec identified by the conversation instead of creating another.
- Name the context files and relevant API symbols in the spec. Separate current
  behavior, requested behavior, and unimplemented research goals. Give acceptance
  criteria stable IDs (`AC-1`, etc.) and observable verification methods.
- Use test-driven development (TDD) for the implementation proposal. Organize
  behavior changes into small Red → Green → Refactor slices. For each slice,
  identify the acceptance criteria, proposed test paths/names, inputs or fixtures,
  independent expected assertions, intended initial failure, focused test command,
  smallest implementation step, and possible refactoring. Planning describes the
  tests; it does not create or run them before implementation is authorized.
- By default, finish drafting with status `Draft` and a concise review summary;
  resolve drafting and technical-planning questions before presenting it for
  approval. Wait for the user's spec approval before changing implementation.
  Approval in chat is sufficient: record it in the spec. An explicit request to
  draft and implement without a checkpoint authorizes both once the clarification
  loops are resolved; record that authorization.
- Once approved, implement, test, review, and update docs autonomously within
  scope. If new ambiguity in intent or technical design appears, reopen the
  relevant clarification loop before dependent work. Also ask before materially
  changing the agreed behavior, scope, mathematical model, compatibility, or budget.
- If the agreement must change, explain the reason and revise the spec before
  dependent work. Never weaken acceptance criteria or valid assertions merely to
  make checks pass. Keep unfinished criteria visible.
- Small spelling, formatting, or documentation corrections that do not change
  behavior can proceed without a feature spec. Workflow setup explicitly requested
  by the user can also proceed directly.

## Implementation and evidence

- Keep changes focused. Preserve existing user edits; record the starting working
  tree so the final report can distinguish this task's changes from prior work.
- Update the corresponding `docs/api/` files in the same change when signatures,
  data formats, defaults, semantics, validation, or CLI behavior change. API docs
  describe what is implemented; proposed contracts belong in draft specs.
- After approval, establish the test baseline and execute each planned TDD slice:
  write the test and observe the intended missing-behavior/API failure (Red), make
  the smallest change that passes it (Green), then refactor if useful and rerun
  the affected tests. Record actual commands and Red/Green/refactor results in
  the spec. An unrelated setup or syntax error is not valid Red evidence. If a
  test already passes, record existing coverage instead of manufacturing failure.
  Keep documentation/formatting-only exemptions; when an automated behavioral
  test is unsuitable, explain why and specify another verification method.
- Use meaningful regression and acceptance tests. Verify modeling changes on tiny
  independently checkable cases. Distinguish exact reference results from heuristic
  observations; never claim general optimality from a fixed-seed QAOA run.
- Preserve the problem statement's current research assumptions. In particular,
  `[profit, cost]` order, weighted mutually exclusive options, explicit zero choices,
  and equivalence to the selective model matter for future Selective-MCKP work.
  Legacy RAM tests do not establish correctness for that target model.
- Record commands, observed results, limitations, and acceptance-criterion evidence
  in the spec. Mark it `Implemented` only when its criteria are satisfied. The user
  marks acceptance through chat; then record `Accepted`.
- Review the final diff against the spec. Prefer a separate review context when
  available; accurately label self-review and unresolved findings.

## Repository checks

Install with `uv sync --locked`. Run from the repository root:

```bash
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
git diff --check
```

If the existing environment is ready but network/cache access prevents `uv`, use
`.venv/bin/python -m pytest` and `.venv/bin/ruff` and disclose the fallback. Mypy is
available but is not a required gate until a type-checking baseline is agreed.
Do not regenerate the lockfile or change dependencies merely to run checks.

## Final response contract

After implementation, always report:

1. What changed and the spec's status/path, when applicable.
2. Verification results and any remaining limitations or decisions.
3. A fenced directory tree of **all files changed by this task**, including new,
   modified, deleted, and renamed files. Label entries `A`, `M`, `D`, or `R`; show
   old and new paths for renames. Include docs and configuration, not just code.

Build the tree from the actual diff and untracked files, compared with the task's
starting state. Do not attribute pre-existing changes to this task. If a file also
had user edits, identify your contribution. Example:

```text
quresal/
├── docs/
│   ├── api/selective-mckp.md                [M]
│   └── specs/001-validate-allocation-data.md [A]
├── src/quresal/selective_mckp.py            [M]
└── tests/test_selective_mckp.py             [M]
```
