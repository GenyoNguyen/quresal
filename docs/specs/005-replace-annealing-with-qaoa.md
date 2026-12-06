# Replace simulated annealing with QAOA

- Status: Accepted
- Spec ID: 005
- Approval: User explicitly requested “PLEASE IMPLEMENT THIS PLAN” with the
  complete implementation plan in chat on 2026-12-06.
- Acceptance: User accepted the spec and requested remaining closeout work in
  chat on 2026-12-06.
- Clarification: Resolved. Q-12's runtime improvements passed with the original
  workload and resource agreement unchanged.

## Goal

Replace simulated annealing throughout Python and both CLIs with QAOA, using
separate reusable Ising and QAOA APIs. Execute locally in Qiskit Aer with
FakeKingston connectivity, native gates and noise. Preserve Selective-MCKP
semantics, independently check the encoding, and report auditable samples and
comparisons against the existing classical methods.

## Context read before drafting

- [Problem statement](../../PROBLEM_STATEMENT.md), sections 2–4: weighted
  Selective-MCKP, explicit skips, penalty QUBO, Qiskit/Aer research target,
  classical references, metrics, and initial experiment settings.
- [API index](../api/README.md), [allocation model](../api/selective-mckp.md),
  [QUBO](../api/qubo.md), [baselines](../api/baselines.md),
  [CLI](../api/cli.md), and [generation](../api/generation.md).
- [Workflow](../WORKFLOW.md), [template](TEMPLATE.md),
  [agent instructions](../../AGENTS.md), and [README](../../README.md).
- `src/quresal/selective_mckp.py`: `SelectiveMckpData`,
  `load_selective_mckp_data`, `build_selective_mckp_model`.
- `src/quresal/qubo.py`: `QuboModel`, `QuboResult`, `build_qubo`,
  `solve_qubo`, `interpret_allocation`.
- `src/quresal/_baseline_qubo.py`: `solve_qubo_baseline`;
  `src/quresal/_baseline_types.py`: `METHODS`, `BaselineConfig`,
  `BaselineResult`, `validate_baseline_result`, QUBO accounting/validation;
  `src/quresal/baselines.py`: `solve_baseline`, `compare_baselines`, `_summarize`.
- Both runner scripts, `tests/test_qubo.py`, `tests/test_baseline_qubo.py`,
  relevant model/CLI/exact-reference tests in `tests/test_selective_mckp.py`,
  `tests/test_cli.py`, `tests/test_baseline_cli.py`, and
  `tests/test_baseline_highs.py`.
- `data/README.md`, `data/selective_mckp_4x2.json` and its provenance sidecar;
  `pyproject.toml`, `uv.lock`, and installed dependency metadata.
- Related specs: [003](003-classical-baseline-algorithms.md) and
  [004](004-integrate-qubo-comparisons.md). Their historical agreements and
  evidence remain historical; this change must explicitly identify which
  contracts it supersedes.
- Installed Qiskit Algorithms `QAOA`/`SamplingVQE` and Aer `SamplerV2` sources;
  official [QAOA API](https://qiskit-community.github.io/qiskit-algorithms/stubs/qiskit_algorithms.QAOA.html),
  [Aer SamplerV2 API](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.primitives.SamplerV2.html),
  and [COBYLA API](https://qiskit-community.github.io/qiskit-algorithms/stubs/qiskit_algorithms.optimizers.COBYLA.html),
  inspected on 2026-12-06. Online Aer documentation currently describes
  0.18.4; local 0.18.2 source is the authority for the locked environment.
- Official [FakeKingston reference](https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/fake-provider-fake-kingston),
  [fake provider overview](https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/fake-provider),
  and [Aer simulation methods](https://qiskit.github.io/qiskit-aer/tutorials/1_aersimulator.html).
  FakeKingston is a 156-qubit snapshot backend in `qiskit_ibm_runtime.fake_provider`.
  Neither that package nor its dependency appears in the current environment or
  lockfile. Supporting it requires a planned dependency/lock update after approval.

### Current behavior and research gap

The loader preserves upstream `[profit, cost]`; the model adds one `(0, 0)`
skip per group and enforces exactly one weighted option and a shared budget.
`build_qubo(model, penalty=20.0)` retains the mapper and converted variable
order. Conversion can introduce bounded binary slack or use a special-case
inequality penalty; total converted bits must be measured, not estimated solely
from the nominal slack formula.

`solve_qubo` is a NumPy simulated annealer with reads/sweeps and a cooperative
deadline. Both CLIs call the shared `method="qubo"` adapter. Comparisons run
`highs`, `partition_optimal`, `hld`, `qubo`; reports use schema version 2.
Raw infeasible candidates are retained; valid objectives/gaps are null for
invalid allocations. Only full-instance certified HiGHS supplies an exact
reference. No repair, feasible-sample filter, or fabricated QUBO fallback exists.

There is no Ising conversion, quantum circuit execution, QAOA parameter search,
quantum sample distribution, quantum resource guard, or quantum sample-rate
reporting in Quresal. The inspected API pages accurately describe these limits;
no immediate correction to implemented API documentation was identified.

Installed dependencies are Qiskit 2.4.2, Aer 0.18.2, Algorithms 0.4.0,
mapper 0.1.0, NumPy 2.5.4, and SciPy 1.18.1. The installed QAOA accepts
`BaseSamplerV2`, optimizer, depth `reps`, initial point, callback, and transpiler.
Aer provides `SamplerV2(default_shots=..., seed=..., options=...)`.
`SamplingVQE` samples during optimization and again at the final parameters;
its best measurement can come from optimization rather than the final sample.
These interfaces enable a design, but do not establish a working integration.

Starting working tree: clean (`git status --short` produced no entries).

## Requirements and examples

### R1. Replace the solver and expose reusable APIs

Keep QUBO construction separate from Hamiltonian construction and quantum
execution. Both CLIs call one shared allocation adapter; neither duplicates the
encoding, circuit, optimization, sample selection or validation logic.

Replace method `qubo` with `qaoa`. Default comparison order becomes
`highs`, `partition_optimal`, `hld`, `qaoa`. Remove annealing execution,
`solve_qubo`, `QuboResult`, reads/sweeps configuration and flags. Provide no
compatibility aliases, wrappers or report versions. Omit `schema_version` from
every comparison report, including classical-only reports. Historical specs
retain their original evidence.

Public interfaces:

```python
# quresal.qubo
build_qubo(model: SelectiveMckpModel, penalty: float | None = None) -> QuboModel
interpret_allocation(qubo: QuboModel, bits: numpy.ndarray) -> numpy.ndarray

# quresal.ising
IsingHamiltonian(
    operator: SparsePauliOp,
    offset: float,
    scale: float,
    variable_names: tuple[str, ...],
)
build_ising(qubo: QuboModel) -> IsingHamiltonian
# energy(bits) returns the original-scale QUBO energy.

# quresal.qaoa
QaoaConfig(
    depth=1, iterations=25, shots=128, final_shots=1024,
    learning_rate=0.1, perturbation=0.1, initial_point=None,
    time_limit_s=300.0, max_active_qubits=20, max_memory_mb=2048, threads=1,
)
solve_qaoa(
    hamiltonian: IsingHamiltonian, *, config: QaoaConfig | None = None,
    seed: int = 7, deadline: float | None = None,
) -> QaoaResult
```

Use frozen public dataclasses, without promising deep immutability of contained
Qiskit objects, arrays or metadata. `QaoaResult` contains `counts`,
`sampled_parameters`, `mean_energy`, `timed_out`, `sample_source` and `metadata`.
Counts map logical-register strings `q[n-1]...q[0]` to positive integer shot
counts. Convert with `bits[i] = int(label[n-1-i])`. Parameters are the explicit
vector used for that population; mean energy is recomputed from those counts,
including the original offset and scale. Empty populations have empty counts,
null sampled parameters/mean/source and truthful timeout diagnostics.

The generic quantum API does not know allocation choices or select a feasible
candidate. The shared allocation adapter does that with the original data and
converter. Remove the annealing-specific adapter or replace it with a focused
`_baseline_qaoa.py` adapter.

Use `BaselineConfig.qaoa: QaoaConfig` in place of `qubo_reads`/`qubo_sweeps`.
Retain `BaselineConfig.solver_seed` as the root seed passed to `solve_qaoa`.
Retain native-method `BaselineConfig.time_limit_s=60`; quantum limits live in the
nested configuration. No package-root re-exports or new installed entry points.

### R2. Preserve the allocation model and use sufficient penalties

Preserve upstream `[profit, cost]`, original option order and duplicates, one
explicit `(0,0)` skip per group, exactly-one group constraints, integer weighted
costs, additive profits and the shared budget. Preserve mapper interpretation,
actual converted variable order and existing bounded slack/shortcut behavior.
Do not infer auxiliary bit count solely from a nominal slack formula.

Let `S` be the Python integer sum of all original profits. Automatic penalty is
`P=S+1`. An explicit finite numeric penalty is accepted only if `P>S`.
Reject Boolean, nonpositive, nonfinite, insufficient and unrepresentable values
with `ValueError` naming the problem. Check the actually represented penalty
still exceeds `S`; reject nonfinite conversion coefficients/energies. Both CLIs
always use automatic penalties and expose no override.

This is a sufficient bound in exact arithmetic, not a universal floating-point
equivalence guarantee. Retain the shared baseline input envelope and state its
limitations for squared coefficients. A sufficient penalty does not guarantee
feasible or optimal QAOA samples. Original allocation feasibility ignores whether
a measured slack representation minimizes its penalty: validate exactly one
choice per group and original total cost `<=B` independently.

### R3. Convert the complete QUBO into a normalized Ising Hamiltonian

For `E(x)=c+l·x+xᵀQx`, collect `a_i=l_i+Q_ii` and
`b_ij=Q_ij+Q_ji` for `i<j`. With `x_i=(1-Z_i)/2`:

```text
offset = c + sum(a_i)/2 + sum(b_ij)/4
h_i = -a_i/2 - sum(b_ij incident on i)/4
J_ij = b_ij/4
scale = max(1, max(abs(h_i)), max(abs(J_ij)))  # empty sets contribute zero
operator = (sum(h_i Z_i) + sum(J_ij Z_i Z_j)) / scale
E(x) = offset + scale * <x|operator|x>
```

Use both matrix triangles and diagonal terms. Retain every logical variable,
including variables with zero coefficients. The operator is a diagonal
`SparsePauliOp` with its full qubit width; retain a zero operator of that width
when constant-only. Omit the identity offset from evolution, preserve it for
energy/reporting, and validate shapes, names, finite coefficients and positive
finite scale. Reject an empty Hamiltonian, non-diagonal or inconsistent public
containers rather than simulating invalid input.

### R4. Execute the agreed circuit and SPSA search

Use Qiskit's `qaoa_ansatz` and Qiskit Algorithms `SPSA`, with explicit Quresal
orchestration. Use `|+>` initialization, X mixer and the sampled mean normalized
penalized-energy objective. One run has one parameter initialization.

Explicit angle order is `[beta_0,...,beta_p-1,gamma_0,...,gamma_p-1]`. Bind named
parameters explicitly, without relying on incidental Qiskit ordering.
Default angles are seeded uniform beta in `[0,pi)` and gamma in `[0,2pi)`;
accept an optional finite length-`2p` tuple. Do not constrain or wrap optimizer
angles afterward.

Use first-order SPSA with one perturbation pair per iteration, no automatic
calibration, blocking, extra resampling, second-order updates or iterate
averaging. For zero-based `k`:

```text
a_k = learning_rate / (k+1)**0.602
c_k = perturbation / (k+1)**0.101
```

Use the last iterate for final measurement. Count actual objective calls and
sample shots around the objective wrapper, not solely SPSA's reported `nfev`.
The inspected optimizer makes a final objective evaluation before returning;
with K iterations and no interruption, ordinary execution has `2K+1` objective
evaluations plus a separate final measurement. At defaults this is 51 objective
evaluations and 7552 total shots, not including any failed/uncompleted calls.
Avoid an SPSA callback that introduces another objective evaluation per iteration.
Record requested, attempted and completed work separately.

For a constant-only Hamiltonian, skip SPSA, sample the configured circuit at its
initial angles with `final_shots`, and report the shortcut and zero optimization
iterations/evaluations. Irrelevant cost parameters need not occur in the compiled
circuit; retain their specified positions in reported input parameters.

Derive separate reproducible seed streams from the solver seed for initialization,
SPSA, transpilation and each simulation. Record the derived seed for each job.
Use a deterministic seed-splitting rule and test independent streams and call
order. Qiskit's SPSA RNG is seeded per run; do not promise simultaneous in-process
optimizer independence or cross-platform bitwise equality. Quantum sampling and
routing reproducibility are bounded to the same locked numerical environment.

Validate positive non-Boolean integer depth, iterations, objective/final shots,
qubit/memory limits and threads; `max_active_qubits<=156`. Reject zero ordinary
iterations. Learning/perturbation magnitudes and time limits must be positive
finite numbers. Seeds follow the existing solver range `[0,2**31-2]`.
An optional absolute monotonic deadline must be a finite non-Boolean int/float.
Malformed angles, shapes, bits, counts, nonfinite energies and invalid containers
are errors. Counts must have the requested logical width and a valid, consistent
shot total; no truncation, fabricated counts or silent coercion of bad values.

### R5. Simulate the full FakeKingston target with bounded resources

Add `qiskit-ibm-runtime==0.52.1` and required transitive dependencies. Preserve
existing direct dependency versions; reopen the dependency decision on conflicts.
Use the packaged FakeKingston snapshot offline, recording provider/Aer/Qiskit/
Algorithms/mapper/NumPy versions and snapshot identity/checksums. Do not refresh
the snapshot or use IBM accounts, network jobs or remote hardware.

Use CPU Aer statevector simulation with noisy trajectories and the backend-derived
noise model, including its gate/readout and default relaxation error components.
Match native gates and connectivity. Use seeded automatic layout/routing on the
full target at compilation optimization level 1. Preserve logical measurements
in an n-bit classical register through routing; report the physical layout and
measurement mapping. Compile the parameterized circuit for reuse across angles.

Following Q-12's request to investigate equivalent runtime improvements, enable
Aer shot branching and three-qubit fusion. Restrict serialized local noise to
the routed physical sites without renumbering or changing applicable channels;
preserve default errors and custom relaxation passes. This is an execution
optimization, with unchanged circuit, noise, workload and resource agreement.

Count all logical allocation/slack qubits before simulation and all active
physical/routing qubits after compilation. Enforce the configured cap before
submitting work. Idle full-target register positions must not force a 156-qubit
state allocation: enable Aer idle-qubit truncation and verify actual active
simulation width. Keep the physical calibration/noise addresses intact.

Defaults are `300 s`, `20` active qubits, `2048 MiB` Aer memory and `1` CPU
thread. Apply the configured Aer thread/memory limits and keep compilation
process count controlled. The memory option limits Aer, not the whole process.
Over-cap, memory/backend or unsupported-operation failures are execution errors.
Report actual logical/active/device widths, physical qubits, circuit depth and
gate counts. Never silently switch to noiseless execution, a different device,
unrestricted connectivity, another simulation method or a classical fallback.

### R6. Apply one cooperative whole-method deadline

Start the shared adapter's quantum deadline before model/QUBO/Ising/backend
preparation. The engine uses the earlier of the supplied deadline and its own
configured whole-call limit. Check before/after stages and every sampler job,
including final measurement, and before returning. In-flight operations can
overrun; report measured wall time and deadline excess without claiming a hard
process-kill guarantee.

A completed final batch supplies `sample_source="final"`. If it completes after
expiry, retain it but mark timeout. Without a final batch, retain the completed
objective batch with lowest measured mean energy, break batch ties by earliest
completion, and label `sample_source="optimization_partial"`. Do not pool batches.
Its sampled parameters, shot count and rates must match that exact population.
Before any completed measurement, a timeout has no candidate or fabricated skip.
Execution errors outrank timeout and clear valid allocation/objective fields.

### R7. Decode samples, select candidates and report evidence

Assess every distinct bit string in the reported population against the original
allocation constraints. Choose highest feasible profit, then lower resource cost,
lower QUBO energy, then lexicographically smaller variable-order bit vector.
If none is feasible, keep the lowest-energy raw sample, breaking ties by that
bit-vector order. Do not repair samples. Retain the raw minimum-energy diagnostic
even if the selected feasible candidate differs.

Preserve the shared `BaselineResult` original-unit fields. Completed feasible
results use `feasible`, completed batches without feasible allocation use
`infeasible`, and expired calls use `timeout` with actual candidate feasibility.
Invalid/unavailable allocations have null valid choices/profit/cost/gaps.
No QAOA result has a global certificate; only certified full-instance HiGHS
supplies exact comparisons. Preserve existing native fallback semantics.

Persist in JSON the reported population's complete counts, source, actual shot
denominator, raw and selected candidate diagnostics, original/normalized energies,
offset/scale/penalty, initial and sampled/final parameters, configuration, derived
seeds, optimizer termination and actual work, snapshot identity and circuit/layout
diagnostics. Optimization history contains completed evaluation parameters, mean
energies, seeds and work counts, not every intermediate count distribution.
Use `metadata.qaoa`, identify Quresal orchestration/Qiskit SPSA/Aer/FakeKingston
accurately, and retain generic source/config/error/timing fields.

For all shots T in that population:

- Feasibility rate = originally feasible shots / T.
- With certified reference optimum P*, sample optimal-success rate =
  originally feasible shots with profit P* / T, including when P*=0.
- No samples: both rates null. No certified reference: optimal-success null
  with a reason. Standalone execution does not invoke HiGHS automatically.
- Existing selected-candidate gaps/utilization retain their original semantics;
  zero optimum has an absolute gap and no percentage gap.

Separate model/QUBO/Ising/backend/circuit preparation, transpilation, optimization,
objective circuit execution, final circuit execution, decoding and postprocessing
times, plus end-to-end method wall time. Objective execution is nested within
optimization wall time; overlapping categories must be labeled and not added.
JSON remains finite and output replacement/input protection behavior is preserved.

### R8. Expose the agreed basic CLI controls

Both runners expose `--qaoa-depth`, `--qaoa-iterations`, `--qaoa-shots` and
`--qaoa-final-shots` with defaults 1, 25, 128 and 1024, plus the existing
`--solver-seed` and `--time-limit`. Advanced schedules, explicit initial angles,
memory, threads and qubit caps remain Python-only. Remove the retired annealing
flags; normal unknown-argument errors are sufficient, with no legacy dispatcher.

No time override means 60 seconds per native method and 300 for QAOA. An explicit
`--time-limit` overrides the per-method limit for every selected method.
`--method qaoa` selects QAOA, and `compare` retains the four-method order in R1.
All help text identifies noisy local QAOA, shot meanings, resource/deadline limits
and heuristic status. Human output includes the chosen/raw allocation, original
totals, feasibility/rates, sample source, settings, energies and timings; no
invented group choices when no sample exists. Keep the standalone text-only
output interface and comparison JSON/persistence interface.

### R9. Complete bounded correctness and execution validation

Require exact tiny encoding and circuit checks, controlled integration tests,
tiny real noisy Aer smoke runs and one saved-sample QAOA run that completes its
final measurement batch within the agreed default limits. Do not require a
feasible or optimal QAOA sample. A saved-sample timeout or over-cap error does
not satisfy this criterion: present evidence and revise the agreement before
changing resource budgets or marking implementation complete.

Use the saved instance seed 7 and solver seed 7 for the single manual acceptance
run; tiny backend tests use explicit bounded settings/seeds. No statistical quality
threshold, repeated experimental sweep, benchmark runner or quantum advantage
claim. Exact invariants are independent of sampled quality.

### Independent fixtures

- `items=[[[8,4],[3,1]],[[7,3],[2,2]]]`, `B=4` has nine selective choices.
  Independently enumerated optimum is profit 10, cost 4, choices `(2,1)`.
  Automatic penalty is 21. The two largest profits cost 7 and are infeasible.
- One group `[[21,1],[21,1]]`, `B=2` has constrained optimum 21.
  Automatic penalty 43 gives a double selection energy 1 and legal minimum -21.
  Explicit 42/20 must be rejected; 44 is accepted. Keep the old penalty-20
  counterexample as independent historical polynomial arithmetic (-22 versus
  -21), not as a permitted unsafe builder call.
- `c=5`, `l=(-1,2)`, `Q=[[2,3],[7,-4]]` gives energies `(5,6,3,14)` for
  variable vectors `(00,10,01,11)`. Raw offset=7, fields=(-3,-1.5),
  coupling=2.5 and normalization scale=3. Check all four assignments.
- For one-qubit `H=Z` and one layer, `P(1)=(1-sin(2 beta)sin(2 gamma))/2`.
  At `beta=pi/4, gamma=-pi/4`, P(1)=1. Independently compare an isolated
  ideal circuit/statevector; production execution remains FakeKingston-noisy.
- Controlled weighted-fixture counts: two copies of the feasible optimum
  `(profit=10,cost=4)`, one feasible all-skip and one over-budget allocation.
  Feasibility is 3/4, certified-optimal success 2/4 and selected profit 10,
  regardless of auxiliary-bit degeneracy. Construct bits using the known
  allocation layout and independent slack arithmetic.
- Saved input `N=4,M=2,B=10` has 12 allocation bits, 16 current-mapper converted
  bits and certified constrained optimum 34; original profits sum to 59, so
  automatic penalty is 60. The optimum is not a required QAOA observation.

Use absolute tolerance `1e-10` plus relative tolerance `1e-12` for tiny floating
energy/probability identities, exact assertions for integer totals/counts and
configuration, and no stochastic count/profit threshold. Include zero/free/
duplicate options, all-zero profits, constant Hamiltonians, bad input/counts,
resource boundaries, layout permutations, timeout stages and absent references.

## Non-goals

No annealing compatibility, report versions, remote quantum jobs, alternative
noise models/simulation methods, noise mitigation, constraint-preserving mixers,
repair, multiple starts, experiment runner, quality thresholds, dynamic allocation,
node placement, multiple resources or RAM compatibility. Preserve the generator,
classical algorithms and research model. Do not upgrade unrelated dependencies.

## Clarifications and decisions

The following records actual chat answers on 2026-12-06. Parent questions are
resolved by their listed follow-ups; recommendations were not treated as answers.

| ID / stage | Question | Options, tradeoffs, recommendation | Actual user answer / decision | Affected requirements / slices |
| --- | --- | --- | --- | --- |
| Q-0 / Intent | What work is authorized now? | User request: “Draft a spec for implementing qaoa in replacement for the currently simulated annealing.” | Spec drafting only; no implementation approval. | All |
| Q-1 / Intent | How completely should QAOA replace annealing? | Both CLIs and Python API with annealing settings removed; optional annealing; standalone only. | User: “1 and prefer abstract out the ising hamiltonian and qaoa api and call them in both clis (if not done yet)”. Replace throughout, remove annealing settings, expose separate reusable Ising/QAOA APIs. | R1; S2–S5 |
| Q-2 / Intent | Which execution targets are in this first version? | Noiseless Aer; noise; hardware. | User: “use qiskit aer with `FakeKingston` noise model”. Local noisy Aer is required; topology clarified in Q-10. | R5; S3–S6 |
| Q-3 / Intent and modeling | Preserve fixed penalty 20 or protect the constrained optimum? | Automatic sufficient bound; fixed 20; both. | User selected “Use an automatic sufficient penalty greater than the sum of original profits (Recommended)”. R2 records the automatic policy; Q-8b resolves sufficient-only public overrides. | R2; S1, S3, S5 |
| Q-4 / Technical planning | Overall QAOA design? | Resolved through the individually answered Q-4a–Q-4i questions below. | Standard mean-energy QAOA, normalization, SPSA, schedule, initialization, explicit orchestration, angle order, constant shortcut and positive iterations are answered. | R3–R4; S2–S3 |
| Q-5 / Intent and technical planning | Which measured sample becomes the reported allocation? | Lowest energy versus best feasible; final versus pooled population. | User selected “Highest-profit feasible final sample; retain the lowest-energy raw sample if none is feasible (Recommended)”, including final-batch unfiltered feasibility rate and no repair in the question. Candidate, tie and timeout details are resolved in Q-5a/Q-6e. | R7; S3–S4 |
| Q-6 / Technical planning | Overall work/resource/timeout contract? | Resolved through Q-6a–Q-6e and Q-8g. | CPU noisy trajectories; agreed workload/resources, seeded routing and partial-timeout behavior; common CLI time override. | R4–R6; S3–S6 |
| Q-7 / Technical planning | Reporting contract? | Resolved through Q-7a–Q-7b. | Auditable selected-batch counts/history and all-shot feasibility/success denominators with explicit null rules. | R7; S4–S5 |
| Q-8 / Technical planning | API, CLI and replacement contract? | Resolved through Q-8a–Q-8h. | No compatibility/schema versions; qaoa method; sufficient-only overrides; pinned provider; separated APIs/nested config; basic CLI flags and common time override. | R1–R2, R8; S1–S5 |
| Q-9 / Intent and validation | Completion scope? | Resolved through Q-9a–Q-9b. | Exact tiny checks, real noisy smoke tests and a completed saved-sample final batch within agreed limits; no quality threshold or experiment runner. | R9; AC-6; S6 |
| Q-10 / Technical planning | Does FakeKingston include connectivity and native gates as well as noise? | Full target/routing/noise versus noise-only approximation. | User selected “Match connectivity, native gates, and noise (Recommended)”. R5 requires full device-aware compilation with bounded active simulation width. | R5; S2–S4, S6 |
| Q-11 / Technical planning | Delegate remaining technical choices? | Delegation with recorded decisions versus individual questions. | User selected “Ask me about each remaining technical choice”. No delegation is inferred. | All clarification stages |
| Q-4a / Technical planning | Which ansatz and objective? | Standard uniform-state X-mixer mean-energy QAOA versus constraint-preserving mixer. | User selected “Standard QAOA: uniform initial state, X mixer, minimize mean penalized energy (Recommended)”. | R4; S3 |
| Q-4b / Technical planning | Normalize coefficients? | Maximum absolute nonconstant coefficient with divisor at least 1 versus unscaled. | User selected “Divide by the largest absolute nonconstant Ising coefficient, with a minimum divisor of 1 (Recommended)”. Keep original energy offset/scale in reports. | R3; S2–S4 |
| Q-4c / Technical planning | Which optimizer? | SPSA versus COBYLA versus both. | User selected “SPSA: designed for noisy objectives, usually two evaluations per iteration (Recommended)”. SPSA only; schedule resolved in Q-4e. | R4; S3 |
| Q-6a / Technical planning | Aer method? | CPU noisy statevector versus untruncated MPS versus both. | User selected “CPU statevector with noisy trajectories only; simplest bounded implementation (Recommended)”. | R5; S3, S6 |
| Q-6b / Technical planning | Default workload? | Small versus larger configurable starter. | User selected “Small starter: depth 1, 25 SPSA iterations, 128 shots per objective evaluation, 1024 final shots (Recommended)”. One initialization was stated in the question. | R4; S3–S6 |
| Q-6c / Technical planning | Resource budget? | 300 s / 20 active qubits / 2048 MiB / one CPU thread versus 60 s or larger. | User selected “300 seconds, at most 20 active qubits, 2048 MiB Aer memory limit, one CPU thread (Recommended)”. | R5–R6; S3–S6 |
| Q-8a / Technical planning | Public method/report migration? | Originally proposed schema 3 with naming/alias alternatives. | User: “Do an inplace replacement with no compatibility support. Remove the schema versions.” No compatibility support; omit `schema_version` for every report. Method spelling is answered in Q-8d. | R1; S4–S5 |
| Q-8b / Technical planning | Public penalty override contract? | Automatic sufficient default plus sufficient-only overrides; arbitrary positive research overrides; no overrides. Both CLIs always automatic. | User selected “Automatic sufficient default; allow explicit overrides only when they also exceed the sum of profits (Recommended)”. | R2; S1, S5 |
| Q-8c / Technical planning | FakeKingston dependency/version? | Pin `qiskit-ibm-runtime==0.52.1`, packaged offline snapshot, preserve existing direct versions; another version; investigate vendoring. Official metadata requires Qiskit >=2.3,<3 and Python >=3.10; transitive lock compatibility not yet tested. | User selected “Add qiskit-ibm-runtime==0.52.1 and its required dependencies; use its packaged snapshot offline (Recommended)”. Question also required preserving direct versions and reopening conflicts. | R5; S3, S6 |
| Q-8d / Technical planning | Method name after in-place replacement? | Rename to `qaoa` versus retain `qubo`; no aliases/schema versions either way. | User selected “Rename the method to qaoa so reports identify the algorithm directly (Recommended)”. | R1; S4–S5 |
| Q-4d / Technical planning | Execution architecture? | Explicit Qiskit QAOA-circuit/SPSA orchestration versus Qiskit Algorithms QAOA plus layout/deadline sampler adapter. | User selected “Use Qiskit’s QAOA circuit builder and SPSA optimizer with explicit Quresal orchestration (Recommended)”. | R1, R4–R5; S2–S4 |
| Q-4e / Technical planning | SPSA schedule? | Explicit decaying schedules, automatic calibration with 50 additional evaluations, or constant 0.1/0.1. Question specifies first-order, one perturbation pair, no blocking/resampling and last iterate. | User selected “Explicit decaying schedules: a_k=0.1/(k+1)^0.602 and c_k=0.1/(k+1)^0.101; configurable initial magnitudes, no calibration calls (Recommended)”. | R4; S3, S6 |
| Q-4f / Technical planning | Initialization and seed separation? | Seeded uniform beta [0,pi), gamma [0,2pi), explicit optional 2p vector and separate seed streams; fixed 0.1 angles. Angles unconstrained during optimization. | User selected “Seeded uniform initial angles: beta in [0,pi), gamma in [0,2pi); also accept an explicit 2p angle vector, with separate derived seeds for initialization, SPSA, routing and each simulation (Recommended)”. | R4; S3 |
| Q-6d / Technical planning | FakeKingston placement? | Seeded full-device automatic layout/routing at optimization level 1, reject active-cap overruns; restricted connected subset. | User selected “Seeded automatic layout/routing on FakeKingston, compilation optimization level 1; report the chosen layout and reject if routing exceeds the cap (Recommended)”. | R5; S3–S4 |
| Q-6e / Technical planning | Timeout without final samples? | Retain lowest-measured-mean completed optimization batch, label `optimization_partial`, apply candidate rule and actual denominator; no candidate without final batch. | User selected “Retain the completed batch with the lowest measured mean energy; apply the agreed candidate rule, mark timeout and optimization_partial, and state its actual sample denominator (Recommended)”. | R6–R7; S3–S5 |
| Q-8e / Technical planning | Public API/configuration contract? | Separated `build_ising`/`solve_qaoa`, generic counts/diagnostics, adapter selection, removed annealing APIs and direct-bit decoder; nested versus flat quantum configuration. | User selected “Use this contract with a nested BaselineConfig.qaoa containing QaoaConfig (Recommended)”. | R1; S1–S5 |
| Q-8f / Technical planning | CLI configuration surface? | All quantum settings versus basic knobs with advanced Python-only settings. | User selected “Expose depth, iterations and shots in both CLIs; keep advanced settings in Python only”. Q-8h resolves separate objective/final shot flags; advanced settings remain Python-only. | R8; S5 |
| Q-8g / Technical planning | CLI time override? | Native default 60 s / QAOA default 300 s; explicit common override versus separate quantum flag. | User selected “An explicit --time-limit overrides the per-method limit for every selected method (Recommended)”. | R6, R8; S4–S5 |
| Q-7a / Technical planning | Report details and distributions? | Selected-batch counts/source/denominator, feasibility, raw/selected diagnostics, certified-reference-only sample success, parameter/mean/seed/work history but no other intermediate counts; summaries only; every batch's counts. | User selected “Use the proposed auditable reporting contract (Recommended)”. | R7; S4–S5 |
| Q-5a / Technical planning | Deterministic ties? | Feasible: descending profit, ascending cost, QUBO energy, variable-order bit vector; raw: energy then bit vector; tied partial batches: earliest. Alternative observed frequency on primary-score ties. | User selected “Use these deterministic tie rules (Recommended)”. | R7; S4 |
| Q-9a / Intent and validation | Completion scope? | Exact correctness tests, tiny noisy Aer smoke runs, one saved-sample run within agreed limits; no stochastic quality gate/experiment runner. Alternatives repeated statistical targets or experiment runner. | User selected “Correctness tests, tiny real noisy Aer smoke runs, and one saved-sample run within its agreed limits; no stochastic quality threshold or experiment runner (Recommended)”. | R9; S6 |
| Q-8h / Technical planning | Basic CLI shot controls? | Separate `--qaoa-shots` and `--qaoa-final-shots`; objective shots only with final shots Python-only. Defaults 128/1024. | User selected “Expose both --qaoa-shots and --qaoa-final-shots (Recommended)”. | R8; S5 |
| Q-4g / Technical planning | Explicit initial-angle ordering? | All betas followed by all gammas; layer-interleaved beta/gamma. Bind names explicitly. | User selected “All betas followed by all gammas: [beta_0,...,beta_p-1,gamma_0,...,gamma_p-1] (Recommended)”. | R4; S3 |
| Q-4h / Technical planning | Constant-only Hamiltonian? | Skip SPSA, execute configured circuit at initial angles, label shortcut; reject. | User selected “Skip SPSA, sample the configured circuit at its initial angles, and report the constant-Hamiltonian shortcut (Recommended)”. | R3–R4; S2–S3 |
| Q-4i / Technical planning | Zero iterations? | Require positive iteration count (recommended); permit initial-parameter-only mode. Constant shortcut is separate. | User selected “Require a positive iteration count; reject zero for ordinary runs (Recommended)”. | R4; S3 |
| Q-7b / Technical planning | Sample-rate denominators and missing/zero references? | Feasible shots/all reported shots and certified-optimal feasible shots/all reported shots; null without samples, exact-match success still defined at zero optimum (recommended); conditional feasible-shot success. | User selected “Use these all-shot denominators and null rules (Recommended)”. | R7; S4–S5 |
| Q-9b / Intent and validation | Must saved-sample final measurement complete? | Require final batch within limits and discuss/revise budget if impossible (recommended); accept truthful timeout instead. | User selected “Require a completed final batch; if the limits prevent it, discuss the evidence and revise the budget before completion (Recommended)”. | R9; AC-6; S6 |

Confirmed agreement: full in-place annealing replacement by the separated generic
Ising/QAOA APIs and shared allocation adapter; qaoa method and no schema versions;
automatic sufficient penalties with sufficient-only overrides; noisy local
FakeKingston simulation with real connectivity/native gates; standard normalized
QAOA and explicitly budgeted SPSA; agreed initialization, routing, resource and
timeout rules; best feasible population selection with deterministic ties;
auditable all-shot metrics and basic CLI controls. Completion requires a final
saved-sample batch within limits, without a heuristic quality threshold.
Initial clarification questions were resolved and the user approved implementation.
After the measured timeout, the user chose to preserve every agreed workload and
resource limit and investigate runtime improvements before another acceptance attempt.

## Acceptance criteria

| ID | Observable outcome | Verification method |
| --- | --- | --- |
| AC-1 | Original allocation semantics, automatic sufficient penalty and sufficient-only overrides follow R2. | Independent tiny energies/minima, optimum-10 and penalty-43 witnesses; invalid overrides rejected; existing model/provenance coverage retained. |
| AC-2 | Full-matrix QUBO/Ising energies, offset, scale, variable width and logical/routed measurement interpretation match R3. | Exhaustive fixtures <=10 bits, synthetic asymmetric matrix, non-palindromic strings and controlled physical permutations; stated tiny tolerances. |
| AC-3 | Separate APIs execute the agreed circuit/SPSA/noisy FakeKingston configuration and enforce validation/resources truthfully. | Analytic circuit probabilities, controlled SPSA schedule/work/seed tests, constant shortcut, native-gate/coupling/noise assertions and real tiny noisy Aer counts. |
| AC-4 | Population selection, original-unit feasibility, deterministic ties, metrics, error/partial/timeout outcomes and non-certification follow R6–R7. | Controlled counts, independent totals and 3/4 / 2/4 rates; clock/error cases; exact/no/zero reference cases and shared classical regressions. |
| AC-5 | Both CLIs use the shared APIs/adapter and basic flags; qaoa replaces qubo without compatibility/schema versions; native behavior and publication safeguards remain correct. | Help/argument/text/finite-JSON tests, shared-call assertions, no-schema checks for all methods, hashes, publication regressions and tiny real subprocesses. |
| AC-6 | One default saved-sample run completes final measurement within 300 s, 20 active qubits, 2048 MiB Aer memory and one thread; docs/checks/review match the agreement. | Recorded seed-7 run with sample_source=final and no timeout/error, actual resources/timings, API/docs review and repository gates. Feasible/optimal sampled profit is not required. |

## Test-driven implementation plan

These are planned tests, not execution evidence. Do not create/run them before
approval. Run the existing baseline after approval, before implementation.
Each slice records actual Red → Green → Refactor evidence. Reuse already
passing independent tests; unrelated setup/syntax errors do not count as Red.

| Slice | AC IDs | Proposed test paths/names | Fixtures and independent assertions | Intended Red failure | Focused command |
| --- | --- | --- | --- | --- | --- |
| S1 | AC-1 | `tests/test_qubo.py::test_automatic_sufficient_penalty`, `::test_penalty_override_validation`, `::test_selective_minima_preserved` | Penalties 21/43/60; witness minimum -21; 20/42/Boolean/nonfinite rejected and 44 accepted. Update prior fixed-default arithmetic to the explicitly changed policy without removing its independent assertions. Enumerate <=10-bit fixtures and original selective choices. | Existing default remains 20 and unsafe overrides are accepted. Existing model coverage is reused. | `uv run --locked pytest tests/test_qubo.py tests/test_selective_mckp.py -q` |
| S2 | AC-2 | `tests/test_ising.py::test_full_matrix_energy_all_assignments`, `::test_mapper_slack_and_shortcuts`, `::test_invalid_hamiltonian` | Exact synthetic energies/offset/scale above; every assignment of tiny mapper fixtures; names/width/finite/diagonal checks; constant operator retains width. | Missing Ising API. | `uv run --locked pytest tests/test_ising.py -q` |
| S3 | AC-2, AC-3 | `tests/test_qaoa.py::test_one_qubit_probabilities`, `::test_spsa_schedule_and_actual_work`, `::test_parameter_order_and_seeds`, `::test_constant_shortcut`, `::test_fake_kingston_layout_and_noise`, `::test_resource_limits` | P(1)=1 analytic circuit; K=2 controlled optimizer run has five actual objective calls and separate final batch; named beta/gamma binding; independent seeds; nonidentity physical mapping preserves logical counts; real snapshot noise is nonideal and gates/couplings valid; cap checked before sampler submission. Tiny real noisy jobs use depth 1, one iteration, eight objective/final shots and seed 7; assert valid counts, not sampled quality. | Missing quantum APIs/config/execution and resource handling. Dependency setup failures are diagnosed separately. | `uv run --locked pytest tests/test_qaoa.py tests/test_ising.py -q` |
| S4 | AC-4 | `tests/test_baseline_qaoa.py::test_population_selection_and_ties`, `::test_all_shot_metrics`, `::test_deadline_stages`, `::test_invalid_samples_and_error_precedence`; `tests/test_baselines.py` | Controlled 3/4 feasible and 2/4 optimal distribution; higher raw infeasible profit excluded; same-profit cost/energy/lex ties; zero/no references; clock expiry before preparation/after objective/final/validation; one best partial batch without pooling; no fake fallback/certificate. | Missing shared qaoa adapter, dispatch, metadata and validators. | `uv run --locked pytest tests/test_baseline_qaoa.py tests/test_baselines.py -q` |
| S5 | AC-5 | `tests/test_cli.py` / `tests/test_baseline_cli.py`: `test_qaoa_options`, `test_shared_qaoa_adapter`, `test_no_schema_version`, `test_removed_annealing_surface`, `test_time_limit_overrides` | Both basic shot flags, defaults and invalid values; common explicit time override versus 60/300 defaults; no advanced flags/legacy method/imports/schema; finite JSON and full counts/history; byte hash and output protections. Use controlled saved-input report tests and tiny bounded real subprocesses, preserving classical assertions. | Annealing-only flags/dispatch/reporting and schema_version remain. | `uv run --locked pytest tests/test_cli.py tests/test_baseline_cli.py -q` |
| S6 | AC-6 | `tests/test_baseline_highs.py::test_saved_sample_exact`; documented real saved-sample command and required gates | Existing exact reference independently enumerates 81 choices and proves 34; one default seed-7 QAOA command completes its 1024-shot final batch within agreed limits. No repeated full saved-sample quantum runs are needed for report tests. | Missing end-to-end execution until preceding slices; exact reference is existing coverage. Timeout/over-cap leaves AC-6 incomplete rather than weakening it. | `uv run --locked pytest tests/test_baseline_highs.py -q`; `uv run --locked python scripts/solve_allocation.py data/selective_mckp_4x2.json` |

For each slice:

- [x] S1 **Red:** observe default/override failures; **Green:** implement only
  the sufficient penalty policy; **Refactor:** factor validation if useful and
  rerun the independent model/QUBO cases.
- [x] S2 **Red:** missing Hamiltonian API; **Green:** add `ising.py` with full
  matrix mapping/scale/validation; **Refactor:** coefficient collection only
  while preserving every independent energy assertion.
- [x] S3 **Red:** missing QAOA config/execution APIs; **Green:** add `qaoa.py`,
  provider dependency/lock update, seeded circuit/SPSA/Aer orchestration and
  limits; **Refactor:** isolate preparation/sampling where it improves deadline
  and physical/logical mapping checks.
- [x] S4 **Red:** missing adapter/status/rate behavior; **Green:** add shared
  allocation integration, strict sample accounting and result validation;
  **Refactor:** reuse integer totals without altering native algorithms.
- [x] S5 **Red:** old CLI/API surface; **Green:** wire both runners, remove
  remaining annealer APIs/adapter/config and schema versions, migrate call sites
  and tests to the agreed contracts; **Refactor:** shared presentation helpers
  only if useful. Preserve meaningful retired-policy evidence as independent
  arithmetic rather than retaining an unsafe execution API.
- [x] S6 **Red/existing coverage:** identify any remaining integration gap,
  retaining the passing exact reference; **Green:** run the single saved-sample
  acceptance command and repository gates; **Refactor:** only if findings require
  it. Reopen resource agreement if the final batch cannot finish within limits.

Required doc updates after implementation: `docs/api/qubo.md`,
`docs/api/baselines.md`, `docs/api/cli.md`, `docs/api/selective-mckp.md` examples,
`docs/api/README.md`, new `docs/api/ising.md` and `docs/api/qaoa.md`;
`README.md`, implementation-status passages of `PROBLEM_STATEMENT.md` and
`docs/WORKFLOW.md`. Preserve research assumptions and historical specs.
Review any executable examples/data README instructions that reference removed
symbols or flags. Do not publish proposed behavior as implemented before then.

After the approved dependency addition, resolve the lock without upgrading
existing direct versions and use `uv sync --locked`. Run:

```bash
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
git diff --check
```

Use the documented existing-environment fallback only for uv network/cache
failures; disclose it. Mypy remains outside required gates. Record actual
commands/results for each slice, all ACs and required checks. Review the final
diff against the spec, label self-review accurately, and return every task-changed
file in an A/M/D/R tree. Do not modify or run proposed tests during drafting.

## Verification evidence

Implementation is authorized and S1–S6 are implemented/tested. Evidence below
preserves the initial failed resource run and the subsequent passing run.

| Slice / AC IDs | Actual Red or existing coverage | Actual Green | Refactor/regressions |
| --- | --- | --- | --- |
| S1 / AC-1 | 14 failed, 17 passed: fixed default and missing penalty validation. | QUBO/model tests: 94 passed. | Formatting and independent energy/minimum regressions retained. |
| S2 / AC-2 | Missing quresal.ising import; later constant conversion test exposed empty max(). | Ising/QUBO: 43 passed; added constant case then Ising 13 passed. | Self-review added failing invalid-container and integer-overflow cases; fixed conversion to float before coefficient arithmetic. Expanded Ising/shared adapter suite: 43 passed. |
| S3 / AC-2, AC-3 | Missing quresal.qaoa API. | Initial quantum suite: 17 passed in 27.57 s, including real noisy execution. | Expanded analytical, seed, clock, constant, routed native-gate/permutation and work-count tests. Independent backend-timeout test failed before private deadline exception fix. |
| S4 / AC-4 | Missing shared adapter; wrong-population-shot test failed after initial integration. | Initial adapter 8 passed; strict shot check then 9 passed. | Eight tampered-field tests failed before stricter independent validation; five empty-population cases failed before null/count checks. Final adapter suite: 31 passed. |
| S5 / AC-5 | New help test exposed absent QAOA flags; schema check initially hit unmigrated constructor rather than its assertion. | New help/no-schema checks: 2 passed. Migrated CLI/baseline run: 112 passed, 2 fixture failures. | Corrected empty-timeout fixture to clear its population and restored retired-flag negative assertion. Focused adapter/CLI selection: 31 passed, 22 deselected. Full regression evidence follows. |
| S6 / AC-6 | Existing certified sample reference retained; initial default quantum run timed out after 303.176435 s. | After Q-12's equivalent execution improvements, final batch completed in 249.177463 s with unchanged defaults. | Full 51 objective evaluations, 7552 shots and 16 active/simulated qubits; no criterion weakened. |

| Criterion | Planned evidence | Observed implementation result |
| --- | --- | --- |
| AC-1 | S1 independent energies/minima and strict penalty tests | Passed independent penalty, energies, minima and original model/provenance tests. |
| AC-2 | S2/S3 full-matrix/layout tests | Passed full matrix, tiny exhaustive mapper, constant-width, invalid input, overflow and routed interpretation tests. |
| AC-3 | S3 controlled and real noisy tiny execution | Passed configured Qiskit/Aer execution, native-target/noise, schedule, seed, active-width and quantum boundary tests. |
| AC-4 | S4 populations, integer metrics, deadlines and errors | Passed distributions, original totals, all-shot rates, ties, references, strict metadata and deadlines. |
| AC-5 | S5 shared CLI/API reports and native regressions | Passed shared CLI/API, removed interfaces/schema, native behavior and publication regression tests. |
| AC-6 | S6 completed default saved-sample final batch, docs and gates | Passed saved-sample run in 249.177463 s within the original limits; final gates recorded below. |

| Repository check | Observed result |
| --- | --- |
| `uv sync --locked` | Passed with writable temporary cache; approved provider installed with network escalation. Offline locked rebuild also passed. |
| `uv run --locked pytest` | Final expanded regression: 378 passed, one intentional routing-cap fixture warning, 58.31 s. |
| `uv run --locked ruff check .` | Passed after formatting/import cleanup, offline locked environment. |
| `uv run --locked ruff format --check .` | Passed: 48 files already formatted. |
| `git diff --check` | Passed for the implementation diff; new Markdown files checked separately before delivery. |

Review: self-review of actual encoding/circuit/population/deadline contracts,
metadata tampering, native regressions, docs and diff; no separate review agent.
AC-6 passed through runtime improvements within the existing agreement; any future
material budget or behavior change still requires renewed agreement.

## Completion and limitations

The default saved instance now completes final sampling within its 300-second
limit after equivalent execution optimizations. No speculative quality/optimality
claim is made. Tiny exact checks do not establish universal
floating-point equivalence, and cooperative calls may overrun while in flight.
All acceptance criteria and required checks passed. The user accepted the result
in chat on 2026-12-06; status is Accepted.

## Implementation log — 2026-12-06

Starting implementation state: only this task's untracked spec existed; tracked
tree clean. User explicitly approved the complete plan in chat.
Default uv cache was read-only; UV_CACHE_DIR=/tmp/quresal-uv-cache resolves that
without dependency changes. uv sync --locked succeeded. Initial baseline:
330 tests passed in 12.75 s; Ruff check/format and git diff --check passed.

- S1 Red: uv run --locked pytest tests/test_qubo.py -q: 14 failed, 17 passed,
  for fixed default and missing penalty validation. Green: same tests plus
  tests/test_selective_mckp.py: 94 passed. No formulation refactor.
- S2 Red: tests/test_ising.py could not import the planned quresal.ising API.
  Green with QUBO regression suite: 43 passed. A new constant-conversion boundary
  test then exposed max() on an empty coefficient list (1 failed, 12 passed);
  fixed by including 1 in the list. S2 suite then 13 passed. Ruff formatting
  applied to S1/S2 files; focused regression reruns follow subsequent slices.

### Expanded implementation evidence

All commands below ran from the repository root. uv commands use
`UV_CACHE_DIR=/tmp/quresal-uv-cache`. Subsequent runs use `UV_OFFLINE=true`
because isolated editable builds otherwise attempt inaccessible package metadata;
the approved dependency installation used network escalation. The locked
environment remained usable, so final checks do not require a Python/Ruff fallback.

- Dependency update: pinned provider 0.52.1 added; all existing direct versions
  preserved. The only changed existing transitive version was python-dateutil
  4.0.0 → 3.0.0, required by ibm-cloud-sdk-core's >=3.0,<3.1 constraint.
- Additional meaningful Red evidence: invalid QUBO-container values, int64 pair
  overflow, and independent backend TimeoutError handling: 5 failed before fixes.
  Expanded Ising/adapter regression after fixes: 43 passed.
- The first controlled-clock test draft had a fake backend argument-name collision
  and inconsistent root/adapter clocks. Those were test fixture mistakes, NOT
  missing-behavior Red evidence; corrected fixtures then verified existing timeout,
  constant, schedule and routing-cap behavior (46 passed, 2 deselected).
- CLI rendering/publication tests use controlled saved-input populations; real
  subprocess checks use tiny bounded noisy runs. The full default saved quantum
  acceptance had been attempted only once at this checkpoint; the later passing
  run is recorded below.

### AC-6 resource evidence and reopened clarification

Command:
`uv run --locked python scripts/solve_allocation.py data/selective_mckp_4x2.json`

Observed default seed-7 result:
- status=timeout, sample_source=optimization_partial; no final batch.
- method wall time=303.176435 s (cooperative deadline was 300 s).
- allocation/logical qubits=12/16; routed active and simulated qubits=16.
- objective evaluations=22; completed shots=2816; final shots completed=0.
- retained population=128 shots; feasibility rate=7/128=0.0546875.
- chosen feasible profit=18, cost=2, recomputed QUBO energy=42.
  This is a partial heuristic observation, not a reference or certificate.
- backend preparation=3.113365 s, transpilation=0.032468 s,
  objective execution=299.926771 s. Memory/thread settings remained 2048 MiB/1.

The configured ordinary run needs 51 objective evaluations plus 1024 final shots.
Observed throughput suggests roughly 14 minutes; that is an estimate, not a run.
That initial attempt did not satisfy AC-6; timeout was not substituted for
final-batch completion. The subsequent passing result is recorded below.

| ID / stage | Question | Options / recommendation | Actual answer | Affected criteria |
| --- | --- | --- | --- | --- |
| Q-12 / Revised resource planning | How to obtain final sampling after the default 300-second timeout? | Increase quantum default deadline to 1200 s while preserving workload (recommended); keep 300 s and use 10 iterations/64 objective/256 final shots; or investigate runtime improvements with original agreement. | User selected “Keep the current agreement and investigate runtime improvements before another acceptance attempt”. All defaults, limits and AC-6 remain unchanged. | R4–R6, R9; AC-3, AC-6; S3, S5–S6 |

The spec existed as this task's earlier untracked draft at implementation start.
This phase changed its approval, implementation evidence and open resource decision.

### Final independent-work verification

- `UV_OFFLINE=true UV_CACHE_DIR=/tmp/quresal-uv-cache uv run --locked pytest`:
  **373 passed, 1 warning in 90.26 s**. The warning is from the controlled
  routing-cap fixture deliberately adding an active qubit to an already laid-out
  test circuit; real execution tests also passed.
- `uv run --locked ruff check .`: passed.
- `uv run --locked ruff format --check .`: 48 files already formatted.
- `git diff --check`: passed. New/untracked files checked separately.
- Current README/workflow/API local links: no broken links.
- Self-review checked the actual diff, type/count/energy consistency, original
  integer constraints, native regressions, sample selection and deadline error
  precedence. No unresolved code finding remains from that review.
- At this checkpoint AC-6 was incomplete. A later final-batch run below satisfies
  the unchanged resource agreement; acceptance still belongs to the user.

### Q-12 runtime investigation and additional TDD

The user chose to preserve the agreement and investigate before retrying AC-6.
No depth, iteration, shot, time, qubit, memory, thread, precision, routing or noise
defaults changed. Profiling used the seed-7 saved circuit at its initial angles,
single jobs rather than another optimizer run. The circuit has 16 active qubits,
710 RZ, 667 SX and 358 CZ gates, depth 677.

| Bounded probe | Observed wall time | Decision |
| --- | --- | --- |
| 16 shots, original Aer defaults | 2.9725 s | Baseline |
| 16 shots, fusion disabled | 12.0625 s | Reject slowdown |
| 128 shots, shot branching, default two-qubit fusion | 7.6117 s | Useful but insufficient alone |
| 1024 shots, same | 40.6645 s | Final-batch throughput evidence |
| 128 shots, branching plus three-qubit fusion | 5.6758 s | Faster, unchanged noisy channel evolution |
| 128 shots, branching plus four-qubit fusion | 6.7343 s | Reject slowdown |
| 128 shots, three-qubit fusion without branching | 9.7233 s | Retain branching |
| 128 / 1024 shots, branching + three-qubit fusion + active noise channels | 4.6357 / 27.2431 s | Supports an approximately 270-second full run, an estimate pending AC-6 |

The snapshot exports 1286 local/default error entries; 126 apply wholly to these
16 physical sites. Pruning only unused sites avoids repeated model initialization
while preserving every applicable gate/readout error. An exploratory dictionary
round trip exposed a serializable-complex-array incompatibility; it is not used
in production. The implementation shallow-copies the pinned Aer model and filters
its two local error maps, preserving error objects/default errors/custom passes.
This isolated private-API dependency has exact snapshot-serialization regression
coverage. No deprecated reconstruction API, approximation or channel transformation
is used.

Additional Red → Green slice:
- `uv run --locked pytest tests/test_qaoa.py -q -k active_noise`:
  Red **2 failed**, missing `_active_noise_model` API. Cases independently assert
  physical-site/direction filtering, unchanged source/default/readout channels and
  exact FakeKingston serialization for a nontrivial physical edge.
- `uv run --locked pytest tests/test_qaoa.py -q -k execution_optimizations`:
  Red **1 failed**, missing branching option. The case also checks unchanged
  CPU/statevector, one-thread/experiment/shot-parallelism and 2048 MiB limits.
- Implement isolated exact noise filtering, branching and three-qubit fusion;
  retain execution-option and latest actual Aer diagnostics.
- `uv run --locked pytest tests/test_qaoa.py -q`: Green **28 passed, 1 warning
  in 16.53 s**, including real noisy execution, seed/work counts and physical
  measurement mapping. The existing warning is the deliberate cap fixture.

Installed Aer option documentation explains shared-state branching, exact fusion
and the same method/resource options. The pinned
[Aer multi-state executor source](https://github.com/Qiskit/qiskit-aer/blob/0.18.2/src/simulators/multi_state_executor.hpp)
also confirms memory-bounded state allocation and queued branches when capacity
is exhausted. Per-state memory metadata is not interpreted as process peak RSS.
Another default AC-6 attempt is justified by the measured throughput; its result
must still satisfy the original criterion.

Additional self-review regression: direct mutation of a SparsePauliOp Pauli phase
bypassed the canonical zero-phase convention relied on by parity evaluation and
Qiskit synthesis. `pytest tests/test_ising.py -q -k mutated_pauli`: Red **1 failed**
(missing validation). Reject noncanonical phases while retaining normal signed
SparsePauliOp construction. `pytest tests/test_ising.py -q`: Green **18 passed in
0.09 s**. No encoding or supported circuit semantics changed.

The same review found symbolic SparsePauliOp coefficients leaked a NumPy TypeError
instead of the documented validation error. The new symbolic case in
`pytest tests/test_ising.py -q -k invalid_hamiltonian`: Red **1 failed, 8 passed**;
guard object coefficients before numeric validation. `pytest tests/test_ising.py
-q`: Green **19 passed in 0.10 s**. Fully numeric finite operators remain required.

### Passing default saved-sample resource run

Command (offline locked environment, writable cache):
`UV_OFFLINE=true UV_CACHE_DIR=/tmp/quresal-uv-cache uv run --locked python scripts/solve_allocation.py data/selective_mckp_4x2.json`

Observed on 2026-12-06 after Q-12's runtime improvements:
- Exit 0; status `feasible`; sample source `final`; no timeout/error.
- Method wall time **249.177463 s**, below the unchanged 300-second limit.
- Defaults unchanged: depth 1, 25 SPSA iterations, 128 objective shots,
  1024 final shots, seed 7, 20-qubit cap, 2048 MiB Aer memory, one thread.
- **51 objective evaluations**, **7552 completed shots**, final denominator 1024.
- Logical/routed active/simulated width: **16/16/16**; allocation width 12.
- Backend preparation 2.864023 s; transpilation 0.022379 s;
  optimization 218.979874 s (objective execution nested: 218.828241 s);
  separate final execution 27.187994 s.
- Final feasibility rate **29/1024 = 0.0283203125**. Chosen originally feasible
  candidate: profit 34, cost 10, penalized energy 1466 (slack need not be valid
  for original allocation feasibility). This is one heuristic observation;
  the certified classical reference, not QAOA, establishes the optimum of 34.
- Captured command output: `/tmp/quresal-qaoa-acceptance-optimized.txt`.
  The output is temporary evidence; these observations are preserved in this spec.

This run satisfies the saved-sample portion of AC-6 without changing budgets,
reducing work/noise, sample repair or a stochastic quality requirement.

### Implementation closeout

- Final locked regression: **378 passed, 1 intentional fixture warning in 58.31 s**.
- Additional real noisy diagnostic assertions: `pytest tests/test_qaoa.py -q -k
  real_noisy_work_and_seeds`: **1 passed, 27 deselected in 6.70 s**. Actual Aer
  metadata confirms CPU statevector, one state-update/shot thread, 2048 MiB
  memory option and enabled branching; repeated seeds/work counts remain checked.
- Locked environment sync, Ruff check, Ruff format check (48 files), and
  `git diff --check`: passed. Changed-file whitespace and local Markdown links
  checked independently, including untracked additions: passed.
- Existing direct dependency versions remain unchanged; packaged provider is
  exactly 0.52.1. No budgets or research assumptions were revised.
- Final self-review corrected one stale README annealing reference and literal
  newline escapes in project-context documentation. All six acceptance criteria
  now have passing evidence; no unresolved implementation finding remains.
- At the implementation checkpoint, status was **Implemented** and user
  acceptance was **Pending**; the subsequent acceptance is recorded below.
- Task inventory: 36 changed files, including the earlier untracked spec draft
  as modified implementation work, two deletions and nine newly added files.

### User acceptance and final closeout — 2026-12-06

The user explicitly accepted the spec in chat and requested remaining closeout
work. Recorded status **Accepted**, preserving the implementation evidence,
initial timeout and unchanged-budget passing run.

Reviewed all six acceptance criteria and completed slice checkboxes: no
implementation work remains within spec 005. Corrected the README's stale
resource-acceptance wording and the API index's acceptance pointer. These are
documentation-only updates; the recorded 378-test regression and passing default
saved-sample run remain the behavioral verification evidence. Broader numerical
certification, repeated experiments and hardware execution remain outside this
accepted scope.

Closeout verification: `git diff --check`, acceptance status/completed-slice checks,
local Markdown links and changed-file whitespace passed. A starting-state hash
comparison confirms only the spec, README and API index changed during closeout.
Documentation-only work is exempt from behavioral TDD; no behavioral tests or
saved-sample runs were repeated.
