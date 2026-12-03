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
or feasibility guarantee is provided. HLD and QAOA remain unimplemented.
The original RAM examples and their SciPy MILP comparison remain supported.

# Installation

```bash
uv sync --locked
```

## Project layout

- `data/selective_mckp_4x2.json` — upstream-generated 4-group × 2-option
  sample, budget 10; [provenance and regeneration](data/README.md).
- `data/ram_allocation_3x3.json` — legacy example: 3 workloads × 3 optional RAM increments.
- `data/ram_allocation_5x5.json` — legacy example: 5 workloads × 5 optional RAM increments.
- `src/quresal/model.py` — legacy RAM-example loader and binary model.
- `src/quresal/selective_mckp.py` — validated upstream loader and weighted
  allocation model, with an in-memory zero choice per group.
- `src/quresal/qubo.py` — Qiskit QUBO conversion and the small
  simulated-annealing solver.
- `scripts/solve_allocation.py` — runner for Selective-MCKP and legacy RAM JSON.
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
annealing; it does not run QAOA or an HLD/MILP comparison.

The existing RAM commands also remain available:

```bash
.venv/bin/python scripts/solve_allocation.py data/ram_allocation_3x3.json
.venv/bin/python scripts/solve_allocation.py data/ram_allocation_5x5.json
```

The RAM commands report QUBO energy, RAM allocation, utility, and the SciPy
MILP reference. Their independent optional increments differ from the weighted
mutually exclusive configurations in the new dataset.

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
