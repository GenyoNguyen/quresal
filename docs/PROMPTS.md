# Workflow prompts

`AGENTS.md` applies the workflow automatically. Describe your desired outcome;
the agent chooses the draft filename, reads the problem statement and relevant
API docs, clarifies unclear intent and technical choices, and drafts a test-driven
implementation plan before implementation by default. Replace bracketed text
below with task details. None of these prompts require a manually named new spec.

## Start a change

```text
I want [outcome]. Important constraints: [constraints].
For example, [input and expected behavior]. Keep [non-goals] out of scope.

Follow the repository's spec-driven workflow. Draft the spec and plan, choose
the filename yourself, and ask me about unclear intent instead of assuming it.
During planning, ask about unresolved technical choices too, with options,
tradeoffs, and recommendations. Use as many questions and follow-up rounds as
needed; wait for my answers or explicit delegation before settling those choices.
Record the answers and summarize our agreement before presenting the spec for
approval. A provisional draft can track questions that are still pending.
Plan Red → Green → Refactor slices tied to acceptance criteria: proposed test
paths/names, fixtures, expected assertions and initial failures, focused commands,
then the smallest implementation steps. Do not implement or execute the planned
tests during drafting.
```

For this project's next milestone, a context-relevant example is:

```text
Draft a spec for importing and validating a small Selective-MCKP instance from
the generator selected in PROBLEM_STATEMENT.md. Preserve [profit, cost] order
and record generation parameters and provenance. Explain the boundary between
upstream selective data and any internal zero-option representation.
Keep QAOA and running HLD out of scope. Choose the spec filename yourself.
Ask about unclear intended behavior first, then unresolved technical design and
test-strategy choices. Keep asking follow-ups until these are resolved; do not
silently adopt defaults or recommendations.
Propose test-driven Red → Green → Refactor slices with independently expected
answers, invalid-input cases, and focused test commands.
```

## Clarify a technical plan

```text
Review the technical proposal in [existing spec path or title]. Ask me about
unresolved API/data contracts, compatibility, design, modeling, dependency,
testing, or experiment-budget choices. Research facts in the repository first.
Explain the options, tradeoffs, and your recommendation in plain language.
Ask as many follow-up questions as needed and wait for answers or explicit
delegation before settling the plan. Update the same spec and TDD slices with
the decisions; do not implement while those decisions remain unresolved.
```

## Approve and implement

Use this in the conversation containing the draft. In a new chat, identify the
existing spec by its path or title so the agent does not select an unrelated one.

```text
Approved; implement this spec using its Red → Green → Refactor slices.
If intent or technical-planning questions remain unresolved, ask them first;
this approval does not supply their answers. Reopen clarification if new ambiguity
appears during implementation, before dependent work.
Establish the test baseline, write and run each test before changing behavior,
confirm its intended failure, implement the smallest passing change, then refactor
if useful and rerun affected tests. Record actual commands and results; identify
already passing coverage honestly. Complete relevant API-doc updates and repository
checks autonomously. Raise changes to agreed behavior or modeling assumptions
before proceeding with them. Finish with acceptance and TDD evidence, limitations,
and a directory tree of all files changed by this task.
```

## Revise a draft or approved change

```text
Change [requirement or AC-ID] to [desired behavior].
Identify consequences for the problem formulation, API, tests, and scope.
Ask about any unclear intent or technical consequences rather than assuming them.
Update the existing spec and plan first. If this changes an approved agreement,
summarize the revised agreement for review before dependent implementation.
```

## Review in a separate context

```text
Review [existing spec path] against the current implementation diff.
Read PROBLEM_STATEMENT.md and the corresponding API docs, then verify against
source and tests. Check correctness, regressions, missing edge cases, modeling
equivalence, and whether evidence supports each acceptance criterion.
Check requirements and technical decisions against recorded clarification answers
or explicit delegation. Flag any unresolved question or silently assumed decision.
Check the proposed test cases and recorded Red/Green/refactor evidence, including
whether failures reflect missing behavior rather than unrelated setup errors.

Report actionable findings with file locations and concrete failure cases.
Call out any unverified criterion. Do not change implementation during review.
```

## Resume interrupted work

```text
Continue [existing spec path or title]. Read its context, approval, tasks, and
evidence together with the current problem statement, relevant API docs, and
working tree. Resume pending intent or technical questions before dependent work;
do not treat silence or elapsed time as an answer. Resume the next unfinished
TDD slice using recorded Red/Green
evidence; do not invent a Red result or force passing coverage to fail. Continue
authorized unfinished work without creating a new spec.
Report any changed assumptions before dependent work and finish with the
required changed-files directory tree.
```

## Accept

```text
I accept the implemented spec. Record its status as Accepted and summarize
any remaining limitations. [Optional explicit instruction to open or merge a PR.]
```
