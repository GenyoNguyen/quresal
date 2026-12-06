# Spec-driven development

Use one short, versioned spec for each feature or behavior change. The agent
handles implementation within an agreed scope. The two default human checkpoints
are spec approval and final acceptance. Clarification is an ongoing dialogue
within drafting and technical planning, before the spec is ready for approval.

## Sources and ownership

| Source | Purpose |
| --- | --- |
| [Problem statement](../PROBLEM_STATEMENT.md) | Research target, formulation, assumptions, and evaluation plan |
| [API index](api/README.md) and linked module docs | Implemented interfaces and their current limitations |
| Source, tests, and datasets | Evidence of actual current behavior |
| [Agent instructions](../AGENTS.md) | Persistent working rules and verification commands |
| [Specs](specs/) | Per-change agreement, plan, decisions, and evidence |

The problem statement targets Selective-MCKP. The code supports generation,
weighted choices with explicit skips, QUBO conversion, simulated annealing, and
HiGHS/HLD/partition-optimal baselines, shared fixed-penalty QUBO comparisons,
and bounded exact energy/minimum checks. RAM compatibility is removed. QAOA
and broader QUBO equivalence certification remain research goals; keep that gap visible.

`AGENTS.md` is discovered as repository guidance. The other filenames and status
labels here are project conventions. They do not require a workflow framework.

## 1. Describe an outcome

Give the agent the desired result, relevant constraints, examples, and anything
explicitly out of scope. You do not need to provide a spec filename or repeat the
workflow. For example:

> Draft a spec for importing a small instance from the selected benchmark.
> Preserve the upstream format and generation provenance. Keep QAOA and HLD
> execution out of scope.

An ordinary request for a new capability defaults to drafting and pausing for
spec review. An explicit request to complete the whole change without a spec
checkpoint can authorize drafting and implementation together, once unclear
intent and technical choices have been resolved.

## 2. Agent drafts the spec and plan

Before drafting, the agent must read the full problem statement, the API index,
and the API pages corresponding to the affected components. It then inspects
their source and tests. If no implementation exists, it documents that fact and
reads the closest interfaces the feature will connect to.

### Clarify intent, then clarify technical choices

During drafting, the agent asks about unclear goals, behavior, inputs/outputs,
examples, scope, constraints, and success criteria instead of assuming answers.
It uses the repository and previous user answers as context, identifies conflicts,
and asks for clarification wherever the user's intended outcome is still unclear.

During planning, the questions focus on unresolved technical choices: API and
data contracts, integration boundaries, compatibility/migration, dependencies,
mathematical formulation and encoding, solvers, TDD test cases and expected
outcomes, and experiment budgets. The agent first investigates facts in the
implementation and documentation. For choices that remain open, it explains the
options, practical tradeoffs, and its recommendation, then asks the user to decide
or explicitly delegate the choice. A recommendation is not an approved decision.

Both stages use focused batches of questions with as many follow-up rounds as
needed; there is no fixed cap on questions or rounds. The agent checks incomplete
or conflicting answers and keeps asking until the intention and technical plan
are understood. It does not ask the user to repeat established answers or make
mechanical choices such as naming the spec file.

The agent waits for answers before settling dependent requirements, tests, or
design. Neither silence nor elapsed time authorizes a default. It may continue
independent research and maintain a provisional `Draft`, with pending questions
clearly marked. It cannot present the spec as ready for approval or implement
unresolved choices. Skipping a spec-approval checkpoint does not waive clarification.
If the user explicitly delegates a choice, record that delegation and its outcome.

Record questions, stage (intent or technical planning), answers, decisions, and
affected requirements/TDD slices in the spec. Summarize the clarified intent and
technical agreement when presenting the completed draft for approval. If planning
exposes a new ambiguity in intent, return to the intent questions as needed.

### Write the spec and TDD proposal

The agent selects the next unused number under `docs/specs/` and a concise
descriptive slug, such as `001-import-selective-mckp-instances.md`. Numbers order
specs, not implementation dependencies. Ignore `TEMPLATE.md` when numbering;
check for collisions before writing. Continue an existing spec when appropriate.

Copy the [template](specs/TEMPLATE.md), replace placeholders, and keep it short:

- Cite the relevant problem-statement sections and API pages/symbols read.
- Explain current behavior, desired behavior, and the exact gap being addressed.
- Include valid/invalid examples, compatibility, non-goals, and the clarification
  and decision log; mark unresolved questions in provisional drafts.
- Define numbered acceptance criteria with observable outcomes and verification.
- Propose a test-driven implementation plan in small Red → Green → Refactor
  slices, with affected files and required API-doc changes.
- For modeling work, define constraint semantics, objective signs, penalties,
  decoding, independent reference cases, and experiment budgets as applicable.

Avoid speculative architecture and invented benchmark results. Recommendations
and expected test outcomes must reflect clarified requirements and design choices.

For each behavioral slice, map acceptance criteria to proposed test files and
test names. Specify the inputs or fixtures, independent expected assertions,
the intended initial failure, and a focused test command. Then describe the
smallest implementation that should pass those tests and any likely refactoring.
Order slices by their dependencies, including boundary and invalid cases where
relevant. A missing proposed API can be an intended failure; unrelated environment
or syntax errors cannot establish that a requirement is unimplemented.

At this stage, tests and failures are proposals. Do not create test files or run
the planned tests before implementation is authorized. Existing passing coverage
can be reused and must not be made to fail artificially. If an automated behavioral
test is unsuitable, explain why and propose another observable verification method.

## 3. Human approves the agreement

Review behavior, mathematical assumptions, compatibility, and success criteria.
All intent and technical-planning questions must have an answer or explicit
delegation recorded before approval readiness. A reply such as “Approved;
implement it” is enough; the agent records the approval and sets the status
to `Approved`.

Implementation may change internal details without another checkpoint. Changes
to agreed requirements, public behavior, modeling assumptions, or experimental
scope must be surfaced and agreed before the dependent work proceeds. The agent
does not silently change the problem statement to fit its implementation.
If new unclear intent or technical choices emerge after approval, reopen the
relevant clarification loop and update the spec before dependent work continues.

## 4. Agent implements and verifies

The agent records the starting working tree and establishes the existing test
baseline. It then executes the approved slices in order:

1. **Red:** Write the planned test before changing the behavior. Run the focused
   command and confirm failure for the intended missing behavior or API. Diagnose
   unrelated failures separately. If it already passes, record existing coverage
   and reassess what remains to implement; do not manufacture a failure.
2. **Green:** Make the smallest coherent implementation change that passes the
   test, then run the focused tests and relevant regressions.
3. **Refactor:** Improve structure if useful while preserving behavior. Rerun
   affected tests; record when no refactoring was needed.

Repeat without an extra human checkpoint for every slice. Update affected API
docs with the implemented behavior and run the full repository checks at the end.
Small cases should independently verify mathematical equivalence before
approximate-solver performance is evaluated. Derive expected answers from the
spec or an independent reference, not the function under test. An exact solver
result and a heuristic's best observed result are different forms of evidence.

Use the locked environment and these verification commands. Tests, lint, and
formatting also run in CI; the diff-whitespace check runs locally:

```bash
uv sync --locked
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
git diff --check
```

Mypy is installed but is not yet a required gate. Add it through a focused change
after establishing a useful baseline, including third-party typing limitations.
If checks cannot run, record the command and reason; do not present them as passed.

Map acceptance criteria to test names, commands, or other observed evidence in the
spec. Record actual Red failures, Green results, and checks after refactoring for
each slice; planned outcomes are not execution evidence. Identify reused passing
tests or justified alternative verification explicitly. Record remaining
limitations and any decisions made. Mark `Implemented`
only after all acceptance criteria are satisfied. Keep an incomplete change
`Approved` with outstanding tasks visible.

## 5. Review and accept

Use a separate review chat/context when practical, supplying the spec path and
the actual diff. The reviewer checks correctness, regressions, missing cases,
mathematical consistency, and whether the evidence supports the criteria. It
should not assume that passing tests prove the tests express the right problem.
Check that the TDD evidence shows the intended failure and subsequent passing
result, or honestly records existing coverage or justified alternative evidence.
Check that requirements and technical choices match the clarification answers
or explicit delegations; recommendations alone do not establish user agreement.
The implementing agent can self-review if no separate context is available,
but must label that accurately.

After addressing findings and rerunning affected checks, the agent returns:

- The behavior delivered and the spec path/status.
- Acceptance evidence, check results, unresolved findings, and limitations.
- A directory tree of every file changed by the task, with `A/M/D/R` labels.
  Include new/untracked files and both paths for renames. Exclude pre-existing
  changes unless the task also modified those files; explain the added contribution.

The user decides whether to accept and merge. After acceptance in chat, the
agent records `Accepted`. Local instructions do not themselves authorize remote
publishing or merging. The [pull request template](../.github/pull_request_template.md)
provides the same review checklist when a PR is requested.

## Maintenance

Update the corresponding API documentation in the same change as any change to
signatures, models, JSON schemas, defaults, validation, solver semantics, or CLI
behavior. Future APIs remain proposals in specs until implemented. Add a page to
the API index when a new component is introduced.

Keep this process proportional: spelling, formatting, and documentation-only
corrections with no behavior change do not require a feature spec. Keep existing
spec IDs stable; record later changes instead of rewriting historical evidence.
Reusable prompts are in [PROMPTS.md](PROMPTS.md).
