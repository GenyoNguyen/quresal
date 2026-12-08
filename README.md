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

**Implementation status:** Configurable generation and validated loading preserve
upstream weighted alternatives and explicit skips. QUBO construction uses
automatic sufficient penalties; separate Ising and QAOA APIs run local Aer
with FakeKingston native gates, connectivity and packaged noise. GPU execution
is the default; CPU execution is explicitly selectable. The shared
allocation adapter reports actual samples, original totals, feasibility and
comparison metrics alongside HiGHS, HLD and partition-optimal.
Annealing, RAM compatibility and report schema versions are removed.

The historical seed-7 CPU saved-sample run completed its final 1024-shot batch in
249.18 seconds within the 300-second limit. Measured evidence and the earlier
timeout investigation are recorded in
[spec 005](docs/specs/005-replace-annealing-with-qaoa.md).
GPU optimization in [spec 006](docs/specs/006-optimize-qaoa-simulation.md)
completed the same full workload in **40.15, 49.17 and 49.35 seconds** for
seeds 7/11/19 on the RTX 4050 Mobile. Its median was **5.67× faster** than
the paired CPU QAOA reference. These are measurements of this saved input
and hardware, not a general runtime or solution-quality guarantee.
The implementation does not promise feasible/optimal QAOA samples or hardware
execution.

# Installation

```bash
uv sync --locked
```

Linux x86_64 installs GPU Aer 0.18.2 and its locked CUDA 12 runtime packages;
other platforms install CPU Aer 0.18.2. Install only one Aer distribution.
GPU execution requires a working NVIDIA driver and device access from the
calling process. A host terminal can have GPU access while a restricted agent
context does not; use the accessible context rather than replacing a working
driver. On CPU-only systems select `--qaoa-simulator-device CPU` explicitly.

## Project layout

- `data/selective_mckp_4x2.json` — upstream-generated 4-group × 2-option
  sample, budget 10; [provenance and regeneration](data/README.md).
- `src/quresal/selective_mckp.py` — validated upstream loader and weighted
  allocation model, with an in-memory zero choice per group.
- `src/quresal/qubo.py` — Qiskit sufficient-penalty QUBO conversion and
  allocation decoding.
- `src/quresal/ising.py` / `qaoa.py` — normalized Hamiltonians and bounded
  local noisy quantum execution.
- `scripts/solve_allocation.py` — Selective-MCKP QAOA runner.
- `scripts/generate_dataset.py` — configurable upstream generation and provenance.

## Research benchmarks

The research suite evaluates seven methods on 0–1 Knapsack and four on
Multiple-Choice Knapsack. Start with the [benchmark datasets, results, and
reproduction commands](results/skp-mckp-evaluation/README.md). The research
runners use their own Python environment and dependencies.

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

This reports the actual sampled allocation, original profit/cost, feasibility,
sample source and timing. The sample has 12 allocation and 16 converted logical
qubits. Defaults are one QAOA layer, 25 SPSA iterations, 128 objective shots,
1024 final shots, seed 7 and a 300-second cooperative deadline. Simulation
defaults cap active routing qubits at 20, Aer memory at 2048 MiB and threads at
two. Compilation level 2, branching/terminal sampling enabled and fusion width 3
are the measured defaults; GPU batching is available but was slower in the
screened cases. See the measured evidence above; runtime varies by instance.

Both CLIs expose the workload controls, simulator device, compilation level,
thread/shot limits, branching/sampling, fusion width and GPU shot batching.
Other advanced algorithm/resource settings remain Python-only. No repair,
legacy flags, penalty override or reference solve
is hidden in the standalone runner.

```bash
uv run --locked python scripts/solve_allocation.py data/selective_mckp_4x2.json --qaoa-simulator-device CPU
uv run --locked python scripts/benchmark_qaoa.py data/selective_mckp_4x2.json --output benchmark.json
QURESAL_REQUIRE_GPU=1 uv run --locked pytest tests/test_qaoa_gpu.py -q
```

The benchmark measures three complete CPU-reference/GPU-candidate pairs and
retains actual work, GPU diagnostics, timing and provenance. It has a fixed
30-minute budget separate from installation/access setup; the output must be
new. [Spec 006](docs/specs/006-optimize-qaoa-simulation.md) records measured
GPU acceptance and selected defaults. A GPU request never falls back silently.

## Classical and QAOA comparisons

```bash
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json --method highs --json
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json --method hld --partitions 2 --batch-jobs 2
uv run --locked python scripts/run_baselines.py data/selective_mckp_4x2.json --method qaoa --qaoa-iterations 1 --qaoa-shots 8 --qaoa-final-shots 8 --json
uv run --locked python scripts/run_baselines.py --help
```

Without `--method` the order is full-instance HiGHS, partition-optimal, raw HLD,
then QAOA. Native settings remain K=2, 20 HLD iterations, alpha=.9, derived
lambda bound, one worker/native thread and 60 seconds per method. Omitted
time limits preserve the separate 60/300-second defaults; an explicit
`--time-limit` overrides every selected method's limit.

Only certified full-instance HiGHS supplies exact gaps and sample-success
references. QAOA selects highest-profit feasible samples and retains unfiltered
feasibility rates; invalid/absent candidates have null valid objectives.
Timeouts retain a labeled final or one completed optimization population.
Reports are unversioned, include counts/parameters/provenance and have
overwrite/input-protection checks. `--output` persists JSON and replacement
requires `--overwrite`.

See [current API](docs/api/README.md), [quantum configuration](docs/api/qaoa.md),
[baseline semantics](docs/api/baselines.md) and [CLI](docs/api/cli.md).
The pinned local FakeKingston provider requires no IBM credentials or network
after installation. Required transitive dependencies are locked; existing direct
dependency versions are retained.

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
