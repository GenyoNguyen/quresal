# [Concise feature title]

- Status: Draft
- Spec ID: [NNN; agent chooses the next unused number and descriptive filename]
- Approval: [Pending; record the user's actual approval or explicit authorization]
- Acceptance: [Pending; record the user's actual final acceptance]
- Clarification: [Pending | Resolved; both intent and technical planning]

## Goal

[The outcome and why it matters. Keep one reviewable change per spec.]

## Context read before drafting

- Problem statement: [PROBLEM_STATEMENT.md](../../PROBLEM_STATEMENT.md), [relevant sections]
- API index: [Current API](../api/README.md)
- Corresponding API docs and symbols: [list links and symbols actually read]
- Implementation, tests, and data inspected: [paths]
- Related specs: [links, or none]

[Describe implemented behavior and its limitations, then the relevant research
target. Explicitly identify any gap or stale docs. Do not invent existing APIs.]

## Requirements and examples

[State desired observable behavior, input/output or schema details, errors,
defaults, and compatibility. Give concrete valid and invalid examples. For
modeling changes, state objective, constraints, zero-option semantics, penalties,
slack encoding, and decoding where relevant. Delete inapplicable prompts.]

## Non-goals

[Explicit scope boundaries, including planned research features excluded here.]

## Clarifications and decisions

[Ask about every unclear aspect of intent during drafting and unresolved technical
choice during planning. Ask in focused batches and follow up as many times as
needed, without a fixed question or round limit. Investigate facts first; do not
silently assume the user's answer or adopt a recommendation. Record actual user
answers or explicit delegation, and carry their consequences into requirements,
acceptance criteria, and TDD slices. If there is nothing unclear, say so and cite
the established context; do not invent a question or an answer.]

| ID / stage | Question | Options, tradeoffs, recommendation | User answer or explicit delegation and resulting decision | Affected requirements / TDD slices |
| --- | --- | --- | --- | --- |
| Q-1 / Intent | [What desired behavior is unclear?] | [Options and consequences] | Pending | [AC IDs / slice IDs] |
| Q-2 / Technical planning | [What design/test decision is unresolved?] | [Options and consequences] | Pending | [AC IDs / slice IDs] |

[Provisional drafts may keep pending questions. Do not mark clarification Resolved,
present the spec as ready for approval, or implement dependent work while any
intent or technical decision is unanswered. Silence and checkpoint waivers are
not answers. If the user delegates, record its scope and the agent's choice.
Reopen this log if later discussion exposes ambiguity or changes the agreement.]

Confirmed understanding: [Summarize the clarified intended behavior and technical
agreement when all questions are resolved. Spec approval confirms this summary.]

## Acceptance criteria

| ID | Observable outcome | Verification method |
| --- | --- | --- |
| AC-1 | [Specific result] | [Independent example, regression test, or command] |
| AC-2 | [Specific result] | [Test or other evidence] |

[For stochastic work, define instance/algorithm seeds, metrics, budgets, and
tolerances. Distinguish exact guarantees from observed heuristic performance.]

## Test-driven implementation plan

[Plan small Red → Green → Refactor slices in dependency order. Describe tests
here; do not write or execute them until implementation is authorized. Derive
expected assertions from requirements or independent references. Include relevant
boundary, invalid-input, and regression cases.]

| Slice | AC IDs | Proposed test path and name | Inputs/fixtures and expected assertions | Intended Red failure | Focused test command |
| --- | --- | --- | --- | --- | --- |
| S1 | AC-1 | [tests/test_component.py::test_behavior] | [Input and independently expected outcome] | [Missing behavior/API] | [pytest selection] |
| S2 | AC-2 | [Test path/name] | [Input and expected outcome] | [Missing behavior/API] | [pytest selection] |

For each slice:

- [ ] **Red:** [Write the planned test; observe the intended failure before the
  implementation change. If already passing, record existing coverage.]
- [ ] **Green:** [Smallest coherent implementation step and affected files.]
- [ ] **Refactor:** [Possible cleanup and regression checks, or none needed.]

[Repeat this checklist with the actual slice ID for each slice. Unrelated setup
or syntax failures do not count as Red evidence. Do not manufacture a failure
in an already satisfied requirement. If an automated behavioral test is unsuitable,
state the reason and alternative verification method.]

- [ ] Update [corresponding API-doc paths] to reflect implemented behavior
- [ ] Run repository checks and review the diff against this spec
- [ ] Record evidence and return the changed-files directory tree

## Verification evidence

[Fill after implementation with observed evidence, never projected results.]

| Slice / AC IDs | Red command and observed intended failure | Green command and result | Refactor and regression results |
| --- | --- | --- | --- |
| S1 / AC-1 | Pending | Pending | Pending |
| S2 / AC-2 | Pending | Pending | Pending |

[Distinguish planned failures from observed failures. Record existing passing
coverage or justified alternative verification instead of claiming a Red run.
Record "No refactor needed" when appropriate.]

| Criterion | Test, command, or artifact | Observed result |
| --- | --- | --- |
| AC-1 | [Name or command] | [Pending] |
| AC-2 | [Name or command] | [Pending] |

| Repository check | Observed result |
| --- | --- |
| `uv run --locked pytest` | Pending |
| `uv run --locked ruff check .` | Pending |
| `uv run --locked ruff format --check .` | Pending |
| `git diff --check` | Pending |

Review: [Separate review or self-review; findings and resolutions.]

## Completion and limitations

[Remaining limitations, unresolved findings, or incomplete tasks. Set status to
Implemented only after every acceptance criterion is satisfied; set Accepted
only after the user accepts. Include all task-changed files as an A/M/D/R tree
in the final response, excluding unrelated pre-existing edits.]
