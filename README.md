# Quresal

Quantum resource allocation for a static, discrete **multiple-choice knapsack
problem**: select at most one configuration per recipient to maximize total
profit under one shared resource budget. The quantum formulation adds a
zero-cost, zero-profit option per recipient to express the same problem with
exactly one choice per group.

The selected dataset family and classical algorithmic baseline come from
Jakub Krajniak (2026), [*A hybrid Lagrangian-decomposition algorithm for the
large-scale selective multiple-choice knapsack problem*](https://doi.org/10.1111/itor.70276).
Use the [v1.1.2 reproducibility release](https://github.com/jkrajniak/knapsack-hld/releases/tag/v1.1.2)
and its [instance generator](https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/code/instances/generator.py)
to create small numerical benchmarks for QAOA. Each upstream instance stores
`N` groups, `M` options per group, `items[i][j] = [profit, cost]`, and budget
`B`. No LLM training or inference is involved.

Compare the quantum allocator with the released **HLD** algorithm and an
**exact HiGHS** reference on identical instances. The initial project setting
is `N=4`, `M=2`, `R=10`, `correlation="uncorrelated"`, `f=0.5`, `seed=7`,
with an explicit zero option added to each group. These are small instances
from the paper's generator, not a replication of its large-scale experiments.
See [PROBLEM_STATEMENT.md](PROBLEM_STATEMENT.md) for the formulation and
evaluation plan.

**Implementation status:** Configurable dataset generation now prepares a
verified upstream generator and cached isolated runtime. Saved instances run
through validated loading, weighted exactly-one choices with explicit skips, QUBO
conversion, and classical simulated annealing. Feasibility and raw cost/profit
are reported even when the annealer returns an invalid allocation; no optimality
or feasibility guarantee is provided.
HLD, partition-optimal, and a certified full-instance HiGHS reference are available
through Python and a comparison CLI that also includes QUBO simulated annealing
by default. Both runners share fixed penalty 20.0, raw feasibility diagnostics
and cooperative deadlines. Tiny exact tests verify energies and penalty
limitations; QAOA remains planned.
Legacy RAM datasets and APIs have been removed.

# Installation

```bash
uv sync --locked
```

## Project layout

- `data/selective_mckp_4x2.json` — upstream-generated 4-group × 2-option
  sample, budget 10; [provenance and regeneration](data/README.md).
- `src/quresal/selective_mckp.py` — validated upstream loader and weighted
  allocation model, with an in-memory zero choice per group.
- `src/quresal/qubo.py` — Qiskit QUBO conversion and the small
  simulated-annealing solver.
- `scripts/solve_allocation.py` — Selective-MCKP annealing runner.
- `scripts/generate_dataset.py` — configurable upstream generation and provenance.

## Generate a dataset

From the repository root, use any Python 3.11+ interpreter:

```bash
python scripts/generate_dataset.py
python scripts/generate_dataset.py --groups 5 --options 3 --amplitude 20 --correlation weakly --budget-factor 0.25 --seed 42
```

Defaults reproduce the saved sample settings and create
`data/selective_mckp_N4_M2_R10_uncorrelated_f0.5_seed7.json` plus its
`.provenance.json` sidecar. The default `data/` directory belongs to this
repository regardless of launch location. All six parameters are configurable;
filenames include them. Use `--output-dir` to choose a destination and
`--overwrite` to replace matching outputs; either existing file otherwise
causes exit 2.

First setup requires network access and uv on PATH. It verifies the pinned
upstream sources and prepares Python 3.13.5, NumPy 2.5.4, and Pydantic 2.14.4
in an isolated cache, without changing project dependencies. A valid warm cache
works offline without uv. Use `--cache-dir` to override the default XDG/home
cache. Setup/generation/write failures exit 1 with stderr details. See the
[generation reference](docs/api/generation.md) for all defaults, cache behavior,
and output-recovery limits.

## Run

After installation, run the saved benchmark sample from the repository root:

```bash
uv run --locked python scripts/solve_allocation.py data/selective_mckp_4x2.json
```

This runs offline and reports the selected options, original profits/costs,
budget usage, and actual feasibility. The sample has 12 allocation variables
and, with the current converter, 16 total QUBO variables. It runs simulated
annealing with fixed penalty **20.0**, 256 reads, 2000 sweeps, seed7 and a
cooperative 60-second method deadline. Use `--reads`, `--sweeps`,
`--solver-seed`, `--time-limit` or `--help`. It does not invoke a reference
solver; infeasible results retain their actual choices/totals without repair.

## Baselines and QUBO comparisons

```bash
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json --json --output results/sample-baselines.json
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json --method hld --partitions 2 --batch-jobs 2
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json --method qubo --qubo-reads 128 --qubo-sweeps 1000
uv run --locked python scripts/run_baselines.py --help
```

The default compares full-instance HiGHS, equal-budget partition-optimal, raw
HLD, then QUBO simulated annealing on identical coefficients/budget. Only certified full-instance HiGHS
results supply exact gaps. Heuristics may leave budget unused or underperform
one another; timeouts and skip fallbacks are labeled. Settings default to K=2,
20 HLD iterations, alpha=.9, derived lambda maximum, seed7, one worker/native
thread and 60 cooperative seconds per method. QUBO defaults match the standalone
runner. Fixed penalty 20 can admit infeasible QUBO minima; raw invalid profit
never enters exact-gap comparisons. JSON reports now use **schema_version=2**;
external consumers must accept the expanded method/status contract.
Output replacement requires `--overwrite`.
After project installation these runs work offline; `highspy==1.15.1` is a direct
dependency compatible with the existing Python >=3.11,<3.14 range.

See [baseline API/settings/results](docs/api/baselines.md) for Python examples,
all flags, statuses, metrics, cooperative time limits, and documented adaptations
from the paper's pinned release. No RAM schema dispatch or compatibility API remains.

## Test

```bash
.venv/bin/python -m pytest
```

## Agentic spec-driven development

Describe the outcome you want in your next prompt. The agent follows
[AGENTS.md](AGENTS.md): it reads the [problem statement](PROBLEM_STATEMENT.md)
and [relevant API docs](docs/api/README.md), chooses a descriptive spec filename,
and asks about unclear intent and unresolved technical choices. It follows up
as many times as needed before presenting the requirements and a test-driven
implementation plan using Red → Green → Refactor slices. Approve the clarified
spec to start implementation; accept the result after reviewing the evidence.

- [Workflow and human checkpoints](docs/WORKFLOW.md)
- [Reusable prompts](docs/PROMPTS.md)
- [Spec template](docs/specs/TEMPLATE.md)
- [Current Python API and CLI reference](docs/api/README.md)

Implementation responses include verification results and a directory tree of
all files changed by the task. GitHub Actions runs the test, lint, and formatting
checks using the locked environment.
