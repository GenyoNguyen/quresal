# Optimize local noisy QAOA simulation

- Status: Accepted
- Spec ID: 006
- Approval: User explicitly requested “PLEASE IMPLEMENT THIS PLAN” with the
  complete implementation plan in chat on 2026-12-06. Implement within that
  agreement, preserving the full workload and mandatory GPU acceptance.
- Acceptance: User explicitly accepted the current spec in chat on 2026-12-06:
  “Accept the current spec. Do the remaining work.” All implementation and
  verification criteria were already complete; final acceptance is recorded below.
- Clarification: Resolved; mandatory GPU/default/setup decisions and the user's
  working host-terminal access are recorded in Q-8–Q-12 below.

## Goal

Reduce the complete QAOA method call on `data/selective_mckp_4x2.json` to
**strictly less than 60 seconds on this machine**, by tuning compilation and
simulation execution. Deliver shared Python/CLI controls, bounded benchmark
evidence, and measured execution defaults. Preserve depth 1, 25 SPSA iterations,
128 objective shots, 1024 final shots, double precision, and the complete
applicable packaged FakeKingston noise model. **Working execution on the NVIDIA
RTX 4050 Mobile (6 GB VRAM) is mandatory**, including a reproducible GPU-capable
environment and real GPU acceptance evidence. CPU-only success cannot complete
this spec. GPU is the default and must meet the <60-second performance target;
CPU remains an explicit alternative. Installation and access setup time are
separate from the 30-minute performance-benchmark budget.

## Context read before drafting

- [Problem statement](../../PROBLEM_STATEMENT.md), especially §§3.1–3.3 and
  4.1–4.4: weighted mutually exclusive options, explicit skips, sufficient
  penalties, auxiliary-qubit accounting, timing and research limits.
- [API index](../api/README.md), [QAOA](../api/qaoa.md),
  [CLI](../api/cli.md), [baselines](../api/baselines.md),
  [Ising](../api/ising.md), and [QUBO](../api/qubo.md).
- [Workflow](../WORKFLOW.md), [template](TEMPLATE.md),
  [agent instructions](../../AGENTS.md), and accepted
  [spec 005](005-replace-annealing-with-qaoa.md), including its runtime
  investigation, passing resource run and acceptance record.
- `src/quresal/qaoa.py`: `QaoaConfig`, `QaoaResult`,
  `build_qaoa_circuit`, `solve_qaoa`, `_snapshot`, `_active_noise_model`;
  `src/quresal/ising.py`: `IsingHamiltonian`, `build_ising`.
- `src/quresal/_cli_qaoa.py`: `add_qaoa_arguments`, `qaoa_config`,
  `print_qaoa`; both runner scripts; `_baseline_qaoa.py`:
  `solve_qaoa_baseline`, `account_population`; `_baseline_types.py`:
  `BaselineConfig`, `_validate_qaoa_result`; `baselines.py` integration.
- `tests/test_qaoa.py`, relevant adapter/count/deadline tests in
  `tests/test_baseline_qaoa.py`, and quantum CLI/settings tests in
  `tests/test_cli.py` and `tests/test_baseline_cli.py`.
- `data/README.md`, saved 4x2 dataset and provenance, `pyproject.toml`,
  `uv.lock`, installed package metadata and Aer/compiler option documentation.
- Official [AerSimulator reference](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html),
  [versioned Aer 0.18.2 source](https://github.com/Qiskit/qiskit-aer/blob/0.18.2/qiskit_aer/backends/aer_simulator.py),
  [GPU installation guide](https://qiskit.github.io/qiskit-aer/getting_started.html),
  and [compilation optimization guide](https://quantum.cloud.ibm.com/docs/en/qiskit/set-optimization),
  consulted 2026-12-06. Online guides describe newer releases; installed
  Qiskit 2.4.2/Aer 0.18.2 source governs supported options and behavior.
- Revision research: [GPU Aer 0.18.2 package metadata](https://pypi.org/pypi/qiskit-aer-gpu/0.18.2/json)
  lists CUDA 12 dependencies and a Linux x86_64 CPython 3.13 wheel. The
  [versioned installation guidance](https://github.com/Qiskit/qiskit-aer/blob/0.18.2/README.md)
  states that CPU/GPU distributions share import files. Installed dependency
  metadata shows no unconditional transitive requirement for CPU Aer from
  the other direct dependencies. Resolution/runtime compatibility is still
  to be verified after approval; a published wheel is not installation evidence.

### Current behavior, gap and research limits

The engine compiles one measured parameterized circuit per call, at fixed
optimization level 1 with seeded automatic physical layout/routing and
`num_processes=1`. Each objective/final batch binds that circuit and submits
one job. Aer runs noisy CPU statevector trajectories. `QaoaConfig.threads`
already limits OpenMP threads (default 1), but shot/experiment parallelism
are both fixed to 1. Shot branching is enabled, fusion is limited to three
qubits, and only noise channels wholly on routed active sites are serialized.
That exact noise filtering depends on pinned, regression-tested Aer internals.

There is no optimization-level/device/shot-parallel configuration, shared CLI
thread control, benchmark runner, or evidence-based selection protocol.
Current API docs agree with the inspected implementation; their CPU-only and
fixed-compilation descriptions must change when these capabilities exist.
The adapter and validator require `backend="aer_statevector"`; retaining
statevector avoids an unrelated report/method migration.

Spec 005 records a historical default seed-7 complete method time of
249.177463 s: backend preparation 2.864023 s, transpilation 0.022379 s,
optimization 218.979874 s (including 218.828241 s objective execution), and
final execution 27.187994 s. It completed 51 objective evaluations and
7552 shots at 16 logical/active/simulated qubits. These are historical
observations, not a fresh benchmark or a promised fourfold speedup.

Read-only discovery on 2026-12-06 found an Intel Core i5-12450H, 8 cores /
12 logical CPUs available to process affinity, and approximately 31 GiB RAM.
Installed versions are Qiskit 2.4.2, Aer 0.18.2, Algorithms 0.4.0, Runtime
0.52.1, NumPy 2.5.4. `AerSimulator().available_devices()` returns CPU only;
`nvidia-smi` cannot communicate with the driver. The user subsequently specified
the installed GPU as **NVIDIA GeForce RTX 4050 Mobile with 6 GB VRAM**.
That hardware specification is user-provided; runtime GPU access and available
free VRAM remain unverified. Further read-only checks identify the NVIDIA
AD107M RTX 4050 Mobile at PCI address `01:00.0`, driver module `nvidia` loaded,
and matching reported kernel-module/userspace versions 615.78.08. The agent's
environment exposes no `/dev/nvidia*` nodes. The user explicitly reports that
`nvidia-smi` works in their own terminal. Treat host GPU access as user-confirmed
and agent execution-context access as unresolved; these facts do not establish
a broken host driver. Installed system CUDA is 13.4.2; the GPU wheel's CUDA 12
dependencies still need their own resolved runtime. No host repair is justified
solely by the agent's failed command. None of this is real Aer GPU evidence.

Faster compilation settings can change physical placement, gate counts and
therefore noisy sampling distributions, even when ideal measurement semantics
are preserved. Execution-only tuning of an identical routed circuit must
preserve its physical noise channels, but does not promise identical seeded
counts across parallel modes. QAOA remains heuristic; repeated quality
evaluation, hardware execution and quantum-advantage claims remain research.

## Requirements and examples

### R1 — Execution controls and compatibility

Extend the existing flat frozen `QaoaConfig`; keep `BaselineConfig.qaoa`
nested and `solve_qaoa`/`QaoaResult` signatures unchanged. Add these controls
to both CLIs through `_cli_qaoa.py`, with one source of configuration defaults:

| Python field | Shared CLI flag | Contract / starting reference value |
| --- | --- | --- |
| `optimization_level` | `--qaoa-optimization-level` | Python int 0–3, excluding bool; reference 1 |
| `simulator_device` | `--qaoa-simulator-device` | Exactly `CPU` or `GPU`; default GPU; CPU reference must be explicit |
| `threads` (existing) | `--qaoa-threads` | Positive Python int; reference 1; Aer `max_parallel_threads` |
| `parallel_shots` | `--qaoa-parallel-shots` | None or positive Python int <= threads; explicit reference 1; Aer `max_parallel_shots` |
| `shot_branching_enable` | `--qaoa-shot-branching` / `--no-qaoa-shot-branching` | Strict bool; reference True |
| `shot_branching_sampling_enable` | `--qaoa-shot-branching-sampling` / `--no-qaoa-shot-branching-sampling` | Strict bool; reference False; True requires branching enabled |
| `fusion_max_qubit` | `--qaoa-fusion-max-qubit` | Python int 2–5, excluding bool; reference 3 |
| `gpu_batched_shots` | `--qaoa-gpu-batched-shots` / `--no-qaoa-gpu-batched-shots` | None or strict bool; default None resolves False on CPU and to the measured setting on GPU (False before tuning); True requires GPU and branching/sampling disabled |

The explicit CPU reference tuple reproduces the current execution settings;
the new default device intentionally changes to GPU. After R4, change other
execution defaults to the measured winning GPU tuple and record its exact
values here before completion. Keep defaults static; no per-call tuning,
hardware-dependent automatic profile, or automatic GPU fallback. The default
`parallel_shots=None` resolves to the smaller of `threads` and the measured
winning shot cap (1 before tuning); record both requested and resolved values.
Explicit integers greater than `threads` are rejected, not clamped. This keeps
existing explicit `threads=1` calls valid even if the winning default uses
more shot workers. `gpu_batched_shots=None` resolves to the selected GPU setting
on GPU and False on CPU, recording the resolution. Explicit True on CPU is
always invalid. Existing
explicit `threads` arguments keep their meaning; other existing fields and
numerical validation remain unchanged. Existing no-flag calls intentionally
use GPU and fail clearly if GPU access is unavailable; they never fall back.

Valid examples: `QaoaConfig(simulator_device="GPU", optimization_level=2,
threads=4, parallel_shots=4)` and explicit
`QaoaConfig(simulator_device="CPU", gpu_batched_shots=False)`;
both runners accept the corresponding `--qaoa-*` flags. Invalid examples:
optimization level 4/True, threads 0, parallel shots greater than threads,
nonboolean branch controls, sampling with branching disabled, fusion limit 6,
device `auto`, or GPU batching with CPU or branching enabled. Reject invalid
fields before compilation/job submission.
GPU capability failure is an execution error, distinct from malformed settings.

### R2 — Simulation and mathematical invariants

Keep noisy `method="statevector"`, explicitly double precision, truncation,
fusion enabled, experiment parallelism 1 and compilation processes 1.
Pass only the validated execution controls to their corresponding Aer/compiler
options. Set transpiler `approximation_degree=1.0`; no approximate synthesis.
Retain one parameterized compilation per solve, named beta/gamma binding,
seed streams, optimizer schedules and complete population accounting.
Do not batch or concurrently invoke SPSA objective probes in this change.

Preserve original `[profit, cost]`, weighted one-hot choices including zero,
budget/slack encoding, sufficient penalties, normalized Ising Hamiltonian,
energy restoration and logical classical-bit interpretation through routing.
Retain packaged snapshot hashes, all applicable gate/readout/relaxation noise,
and exact active-site noise filtering. Recompute active sites and their noise
after each selected compilation level. No ideal/classical fallback or sample
repair. Preserve cooperative whole-call deadlines and error precedence.

Keep the 20-active-qubit and 2048-MiB Aer limits and 300-second default
deadline. A shorter deadline cannot establish the under-60-second criterion.
Aer memory limits are not whole-process RSS or GPU-VRAM guarantees.
Do not raise caps to obtain a winning result. Requested thread/shot limits
are maxima; Aer may use fewer. Do not claim multithreading from requests alone.

### R3 — Required GPU execution and truthful diagnostics

Check installed Aer device/method capabilities before requested GPU execution;
unsupported GPU raises an actionable error through the existing backend-error
path, with no silent CPU or ideal fallback. On capable systems submit the same
double-precision noisy statevector circuit with `device="GPU"` and existing
caps. A runtime GPU failure remains an error. Configure the single RTX 4050
as the target GPU and record its identifier. GPU batching is a separate tuning
candidate: enable `batched_shots_gpu` only with GPU, branching/sampling off,
`batched_shots_gpu_max_qubits=16` and `cuStateVec_enable=False`. Standard GPU
execution keeps batching off. Keep the existing active-qubit and memory caps;
above the batching threshold report that batching was ineligible rather than
claiming it ran. No multiple-GPU or approximate simulation path is added.

Provide and verify a reproducible GPU-capable dependency setup after spec
approval. Replace the unconditional CPU Aer dependency with mutually exclusive
platform markers: `qiskit-aer-gpu==0.18.2` on Linux x86_64 and
`qiskit-aer==0.18.2` elsewhere. GPU Aer also supplies explicit CPU execution on
the target machine. Keep Python support and other direct locked versions;
deliberately update `pyproject.toml`/`uv.lock` for the GPU package and required
CUDA 12/cuQuantum transitive dependencies. Do not co-install distributions
that own the same import files or overlay an untracked pip installation.
Verify clean `uv sync --locked` and subsequent locked commands retain GPU Aer.
If resolution requires other direct-version or platform changes, reopen that
choice before changing them. Do not replace the system CUDA toolkit merely
because its major version differs from the wheel's packaged CUDA runtime.

Update version discovery: the GPU distribution need not provide a
`qiskit-aer` distribution record. Retain `versions["qiskit-aer"]` as the
imported engine version for report compatibility and additionally record
the actual provider distribution name/version, module path and resolved
CUDA-runtime versions. Test CPU/GPU provider discovery independently.

Access setup first compares the user's working terminal with the actual
agent/child execution context, device visibility, permissions and runtime
library loading. Include necessary environment-access repair in scope.
Use a permitted execution context that can access the GPU; never hide a
CPU run behind GPU labels. Only if separate evidence establishes a host-side
fault may host repair be proposed. Present exact privileged or disruptive
system changes and any restart/reboot need before execution; do not unload
the active display driver or reboot based on the agent-only failure. Record
setup commands/results and any user-assisted steps. Setup time is tracked
separately from R4's performance budget. If access cannot be enabled, keep
AC-7 visibly incomplete instead of weakening GPU acceptance.

Mandatory acceptance requires actual noisy QAOA execution on the RTX 4050
Mobile, with returned Aer diagnostics proving `device="GPU"`, complete shot
accounting and original allocation/energy validation. Controlled GPU mocks,
capability enumeration alone, skipped tests, and CPU results cannot satisfy
this requirement. Preserve 6 GB as total hardware VRAM; report actual free
VRAM separately rather than assuming all of it is available.

Keep `backend="aer_statevector"` and `device="fake_kingston"` as existing
engine/target identifiers. Record `simulator_device` separately. Extend
execution metadata with requested options, resolved simulator options,
capability discovery, compile settings and actual returned Aer diagnostics.
Retain available GPU batching/parallel-shot diagnostics as well; unavailable
GPU optimization diagnostics must not be inferred from flags.
Retain method/device/parallelism/memory/branching/fusion diagnostics for both
the first completed job and latest completed job; keep legacy `aer_execution`
as the latest-job view. Do not fabricate diagnostics missing from Aer.
Include these fields in existing text/JSON paths without a schema-version
change. Stage timings overlap: objective execution is inside optimization.

### R4 — Bounded measurement and selecting defaults

Add `scripts/benchmark_qaoa.py` as a bounded, serial benchmark orchestrator
over the shared allocation API. Its sole dataset for this acceptance is the
saved 4x2 input (SHA-256
`54865813dd763cd0884cec0db3ee0bed3fc5982641878569f194725e8bca8a6f`).
Do not modify it or its provenance. Save a self-contained finite JSON report
to a caller-specified new output path; refuse overwrite. Document its command
and exact candidate/run records in this spec. Benchmark development/tests do
not count as performance evidence.

Use at most **1800 seconds aggregate benchmark elapsed wall time**, including
screening, each call's backend/CUDA initialization, failures, fresh baselines
and confirmation. Dependency installation and agent/host access setup are
separate, as agreed in Q-11; record their elapsed time and finish readiness
checks before starting this budget. Start the benchmark budget
at orchestrator entry; record elapsed time and remaining allowance. Run each
trial in an isolated subprocess, so no backend job can consume an unbounded
budget. Reserve cleanup time and terminate a child at the earlier of its
trial cap or aggregate budget, labeling it externally terminated. Never treat
that interrupted process as a valid solver population or speed measurement.
Normal solver deadlines remain cooperative. Do not start jobs that cannot
fit their allotted cap; incomplete required evidence leaves acceptance open.

Protocol (agent-selected under Q-6 delegation):

1. Record CPU/affinity/RAM, OS/Python and package versions, input/snapshot
   hashes, requested/resolved options, GPU model/UUID/driver, total/free VRAM,
   CUDA provider/runtime, host load and power state when readable.
   Run serially; avoid known competing experiments. Record unavailable fields.
2. Screen compilation levels 0–3 using the parameterized saved-input circuit,
   seeded routing and fixed initial point `(0.2, 0.3)`, using solver seed 7
   for matched screening probes. Reject cap/native-gate/measurement
   violations. Compare circuit depth/two-qubit counts, compilation time and
   128-shot noisy GPU execution at matched parameters/seeds. Compile costs count.
3. Screen GPU standard execution with branching versus GPU batched shots
   with branching/sampling disabled, at the same full noise/double precision.
   Tune host thread caps 1, 2, 4 (within affinity) for these GPU modes, then
   branching/sampling and fusion limits 2–5 one at a time. Use a 1024-shot
   final-batch probe for the best two modes only if the screening allowance
   permits. Retain actual GPU execution metadata for each measurement.
   CPU controls remain available; optional CPU probes use caps 1, 2, 4, 8, 12
   (intersect actual affinity), first
   state-update parallelism (`parallel_shots=1`), then shot parallelism
   (`parallel_shots=threads`); do not exhaust their Cartesian product with
   compilation settings. Prioritize GPU tuning over optional CPU probes. Stop screening
   after 480 seconds including setup; reserve the rest for full runs. Use
   identical fixed angles/seeds within each paired probe. Smaller probes are
   screening only and cannot meet the complete-workload criterion.
4. Confirm one screened GPU winner against the explicit current CPU reference tuple
   using three paired complete calls with solver seeds 7, 11, 19; alternate
   baseline/candidate order between pairs. Each retains depth 1, K=25,
   128/1024 shots, double precision, noise, caps and 300-second deadline.
   Limit each child to 330 seconds or remaining aggregate allowance, whichever
   is smaller. Import/input-loading/process-startup time is reported separately.
   The performance target is `BaselineResult.wall_time_s`, including input
   validation, model/QUBO/Ising construction, setup, compile, optimization,
   final sampling, decoding and result validation; it excludes process startup,
   input-file loading, report serialization and unrelated classical baselines.
5. Record every full call's status, source, counts/work totals, end-to-end and
   stage times, circuit/layout, actual execution diagnostics, feasible-shot
   rate, candidate profit/cost and sample mean. Report per-seed times, median,
   range, and paired speedups. Preserve failed/terminated trials in the report.
   Report quality descriptively; no equal counts or equal optimum requirement.
6. Adopt the candidate's exact static GPU tuple only if all three complete
   candidate runs prove actual GPU execution and finish with `sample_source="final"`, no timeout/error,
   51 objective evaluations / 7552 completed shots, each method time <60 s,
   and its median is below the fresh reference median. Select between screened candidates using the observed probe timings and
   51-objective-plus-final execution estimate; use the three complete-call
   medians for acceptance. This bounded protocol confirms only one candidate
   and does not claim a globally fastest configuration.

If the budget expires or the goal is missed, do not claim a validated fast
profile; keep the mandatory GPU selection and reference execution knobs,
report the fastest valid observations and bottleneck, and leave AC-5 unmet.
Do not relax the target, reduce work, or extend the budget without agreement.
GPU execution is mandatory: if GPU access/setup remains unavailable, leave
AC-7 unmet even when CPU performance passes. CPU timing cannot meet AC-5's
GPU target. No GPU speedup
or runtime guarantee on other inputs/machines is inferred.

## Non-goals

- Changing the optimizer, ansatz, depth, shots, iterations, mathematical model,
  precision, noise fidelity or seed semantics to meet the runtime target.
- Density matrix/MPS/automatic method selection, approximate simulation,
  objective batching, concurrent optimizer runs, persistent cross-call caches,
  arbitrary backend-option dictionaries or a general tuning framework.
- Multiple GPUs, remote/cloud simulation, quantum hardware jobs and cuStateVec
  tuning. Local GPU dependency/access setup, standard/batched GPU tuning and
  real GPU verification are in scope. Unnecessary driver replacement is not.
- General optimality/quality, bitwise cross-profile reproducibility, global
  tuning optimality, scalability studies or rewriting historical spec 005 evidence.

## Clarifications and decisions

All answers were given in this chat on 2026-12-06. Recommendations became
decisions only through the recorded user selections/delegation. Q-2/Q-6/Q-7
retain the original optional-GPU agreement as history; Q-8–Q-12 define the
current mandatory GPU/default/setup agreement.

| ID / stage | Question and options / recommendation | Actual answer and resulting decision | Affected requirements / slices |
| --- | --- | --- | --- |
| Q-1 / Intent | Controls only, controls plus bounded benchmarks/default selection (recommended), or benchmark recommendations only? | “Settings plus benchmarks and evidence-based defaults (Recommended)”. Deliver controls, measurements and measured defaults. | R1, R4; S1–S6 |
| Q-2 / Intent | Target hardware; optional GPU on this machine (recommended), CPU only, or required GPU? | “Target this machine; GPU optional (Recommended)”. CPU acceptance, optional explicit GPU path; discovery recorded above. | R2–R4; S2, S5–S6 |
| Q-3 / Intent | Runtime goal, experiment budget and allowed precision/method tradeoffs? | “With the current dataset, it should take less then 1 minutes. Just do your best to crunch the simulation time to the least as possible.” Established <60-second goal; workload/timing boundaries and budget followed up in Q-4/Q-5. | R2, R4; S6 |
| Q-4 / Intent | Complete saved-dataset call including setup through validation, preserving depth 1, 25 iterations, 128/1024 shots, double precision and full FakeKingston noise (recommended), versus reduced work or broader precision changes? | “Yes; keep that workload and measure the complete call (Recommended)”. Complete method timing defined in R4; no workload/precision/noise reduction. | R2, R4; S2–S6 |
| Q-5 / Technical planning | Up to 30 minutes local benchmarking (recommended), two hours, or no fixed budget? | “Up to 30 minutes (Recommended)”. Aggregate 1800-second bounded protocol; unfinished performance criterion stays visible. | R4; S5–S6 |
| Q-6 / Technical planning | Delegate shared Python/CLI controls, validation/errors, CPU/thread/shot and compilation settings, reproducible benchmark/default selection (recommended), or present design choices individually? GPU installation/driver changes excluded from delegation. | “Delegate those design choices to you (Recommended)”. Agent selected R1–R4, exact TDD cases below, CPU statevector-only design, optional device capability path, staged benchmark and three-seed confirmation. No dependency/driver changes. | R1–R4; S1–S6 |
| Q-7 / Hardware clarification | What GPU hardware is installed? | User requested: “Update the spec with the gpu specifications: nvidia rtx 4050 mobile with 6gb vram”. Record NVIDIA GeForce RTX 4050 Mobile, 6 GB VRAM as user-provided hardware context. GPU remains optional; no driver/dependency changes or successful GPU execution are implied. | R3–R4; S3, S5–S6 |
| Q-8 / Revised intent | Is GPU execution optional or required? | User requested: “Make gpu execution available and a must feature.” GPU execution and real target-machine GPU acceptance are mandatory, superseding the optional-GPU decisions in Q-2/Q-6/Q-7 and their former setup exclusion. Q-9–Q-11 resolve defaults, access scope and budget boundaries. | R1, R3–R4; AC-3, AC-5, AC-7; S3, S5–S7 |
| Q-9 / Revised intent | GPU default with the <60-second target on GPU (recommended), or mandatory GPU support with fastest measured CPU/GPU default? | “GPU default; under-60-second target required on GPU (Recommended)”. CPU remains explicitly selectable; CPU-only results cannot meet GPU performance acceptance. | R1, R4; AC-5; S5–S6 |
| Q-10 / Technical planning | Include project GPU dependencies and necessary host-access repair (recommended, concrete privileged/disruptive steps reviewed before execution), or user handles host access? | “Include dependencies and host-access repair (Recommended)”. Required dependency/lock and access work is in scope; present exact privileged/disruptive system steps before executing them. Agent chooses the package/provider/version-reporting and standard/batched GPU design in R1/R3 under the technical-design delegation. No setup changes performed during drafting. | R3; AC-7; S7 |
| Q-11 / Technical planning | Keep the 30-minute benchmarking budget separate from installation/host setup (recommended), or include all setup within it? | “Yes; setup time is separate (Recommended)”. Dependency/access setup is tracked outside the unchanged 1800-second performance budget; per-call CUDA/backend initialization remains part of each timed call. | R3–R4; AC-4, AC-7; S5–S7 |
| Q-12 / Environment correction | Does the agent's failed GPU query show a host failure? | User stated: “For the record, I can still run `nvidia-smi` so it seems like it's your problem only.” Record working user-terminal access and unresolved agent-context visibility; investigate that boundary first. Do not label the host driver broken or replace it without independent evidence. | R3; AC-7; S7 |

Confirmed revised understanding: make GPU the default and complete this machine's
full saved-input noisy QAOA call on the RTX 4050 Mobile (6 GB) in <60 seconds,
without cutting workload/fidelity. Retain explicit CPU execution. Deliver
reproducible GPU dependencies, agent-context GPU access, truthful diagnostics
and real GPU evidence. Host GPU queries work in the user's terminal; diagnose
the agent boundary before proposing host changes. Setup time is separate from
the 30-minute benchmark budget. GPU standard/batched tuning and the documented
dependency design fall within the technical delegation. Implementation and
benchmark execution still require spec approval.

## Acceptance criteria

| ID | Observable outcome | Verification method |
| --- | --- | --- |
| AC-1 | Strict configuration and identical controls/defaults in both runners; explicit current reference remains representable. | S1/S4 validation, help, propagation and reference-profile tests. |
| AC-2 | Every level preserves ideal measured logical probabilities and native target/measurement validity; execution retains full applicable noise, workload, precision, resources, deadlines and accounting. | S2 independent tiny probability checks; existing exact-noise and controlled-work/deadline coverage; real tiny noisy smoke. |
| AC-3 | Requested/resolved/actual settings are distinguished; GPU unavailability/errors never silently fall back; existing engine/target report identifiers remain valid. | S3 controlled capability/failure/metadata cases, mandatory real GPU smoke on the target machine; finite JSON/adapter tests. |
| AC-4 | Benchmark report retains all trials/configuration/work/timing and hardware/input provenance; total budget and interrupted-trial handling are enforced. | S5 deterministic fake-clock/subprocess/aggregation tests and S6 actual report. |
| AC-5 | All three full GPU candidate calls on saved input prove actual GPU execution and finish final sampling in <60 s each with 51 evaluations and 7552 shots; candidate median beats fresh CPU reference; GPU is the default and measured GPU tuple becomes the execution defaults. | S6 saved JSON, command and three paired per-seed times, actual GPU/work/limits and selected-default evidence. No CI wall-time assertion. |
| AC-6 | API/CLI/research docs describe measured implemented behavior; regression gates and labeled review pass. | Documentation review, required repository checks and changed-file inventory. |
| AC-7 | GPU-capable dependencies are reproducibly installed and real noisy QAOA executes from the intended execution context on this machine's RTX 4050 Mobile (6 GB), with actual GPU diagnostics; GPU acceptance cannot be skipped. | S7 clean locked setup, provider/version discovery, documented agent/host device readiness and setup actions, real GPU workload and validated counts/energies. |

No stochastic solution-quality threshold is implied. Exact analytic checks
verify mechanics; noisy performance runs are observations. If AC-5 fails,
the implementation cannot be marked Implemented even if other criteria pass.
The same rule applies to unmet AC-7. Q-8–Q-12 supersede the historical
optional-GPU, CPU-default and setup-exclusion decisions in the log.

## Test-driven implementation plan

The table below records the approved TDD proposal. Tests were not written or
run during drafting; actual implementation results are recorded below.
All focused commands run from the repository root with `uv run --locked pytest`.
Establish the original CPU baseline before changing dependencies. Execute S7's
dependency/access foundation first, S1–S5 next, S7's real integration after
GPU execution exists, and S6's bounded full-workload performance acceptance last.

| Slice / AC | Proposed test paths/names | Inputs and independent expected assertions | Intended Red failure | Focused command suffix |
| --- | --- | --- | --- | --- |
| S1 / AC-1 | `tests/test_qaoa.py::test_execution_config_validation`, `::test_reference_execution_profile` | Each valid level; default GPU; explicit CPU reference; invalid bool/type/range/device, zero threads/shots, explicit shots>threads, invalid branching combination; None shot cap resolves to min(threads, selected cap), keeping explicit threads1 valid. GPU batch None resolves by explicit device; explicit True with CPU/branching is invalid. | New fields missing or invalid combinations accepted. | `tests/test_qaoa.py -q -k 'execution_config or reference_execution'` |
| S2 / AC-2 | `tests/test_qaoa.py::test_execution_options_propagate`, `::test_compilation_levels_preserve_logical_probabilities`, `::test_routed_noise_for_selected_level`; existing seed/work/cap/deadline/noise tests | Controlled simulator records requested thread/shot/precision options; transpile called once. Tiny one/two-qubit diagonal Hamiltonians, fixed beta/gamma points (0.2,0.3) and (pi/4,-pi/4), routing seeds 7/11, levels 0–3: compare ideal logical probabilities with compacted compiled active-wire circuit mapped by classical measurements, absolute tolerance 1e-10. Validate native gates and physical channels independently for selected active sites. Reuse 2K+1-work, complete-count and timeout/error assertions. | Fixed level/parallel settings ignore config; new compile/precision propagation absent. Already passing noise/accounting tests are reused coverage. | `tests/test_qaoa.py tests/test_ising.py -q` |
| S3 / AC-3 | `tests/test_qaoa.py::test_gpu_capability_and_errors`, `::test_execution_diagnostics`; `tests/test_baseline_qaoa.py::test_simulator_settings_metadata` | Fake capabilities CPU-only vs CPU/GPU; CPU-only default GPU request never submits; GPU-capable mock receives GPU, double, statevector/full noise, target GPU and valid batching options; backend failure is error. Missing actual diagnostics remain unavailable. First/latest metadata correspond to controlled unequal batches; labels and finite JSON retained. Existing CPU-specific real tests explicitly select CPU. S7 supplies mandatory real GPU evidence. | No device choice/capability error or requested/resolved/first-job/GPU diagnostics. Mock coverage is never called hardware evidence. | `tests/test_qaoa.py tests/test_baseline_qaoa.py -q` |
| S4 / AC-1, AC-3 | `tests/test_cli.py::test_simulation_controls`; `tests/test_baseline_cli.py::test_simulation_controls`; help/invalid/finite-report regressions | Both parsers pass the same explicit level 2/thread4/shots4 and branch/fusion/device/batching values to shared config. Omitted device is GPU; explicit CPU works; omitted fields equal QaoaConfig defaults. Invalid combinations yield usage error before solve; runtime GPU unavailability follows existing execution-error exit1. No input/output mutation. CPU-only CLI subprocess regressions select CPU explicitly. | New flags/default device absent or unequal propagation/defaults. | `tests/test_cli.py tests/test_baseline_cli.py -q` |
| S5 / AC-4 | `tests/test_benchmark_qaoa.py::test_budget_and_trial_termination`, `::test_paired_schedule_and_selection`, `::test_report_and_output_protection` | Fake clock/child runner, no real expensive jobs: setup elapsed separately, benchmark1800/screening480, paired seeds7/11/19, explicit CPU references/GPU candidates and alternating order; budget includes per-call CUDA initialization/failures; expiration terminates child. Synthetic GPU times59/58/59 vs CPU200/210/190 qualify; actual CPU under60, GPU59/60/59, timeout, 50 calls, missing final shots/pair or absent actual GPU diagnostics do not. Refuse overwrite; finite JSON contains provenance/all trials. | Missing GPU-aware benchmark/budget/report/selection behavior. | `tests/test_benchmark_qaoa.py -q` |
| S6 / AC-5, AC-6 | `tests/test_qaoa.py::test_selected_execution_defaults`; both CLI default regressions; recorded manual GPU performance acceptance | Expected GPU tuple comes from R4 report, not implementation; defaults/options in both CLIs match it, explicit CPU remains valid. Three real GPU calls meet unchanged complete workload/caps and actual GPU metadata; paired CPU references determine speedup. | Missing selected defaults; if any selected knobs already match, record existing coverage. Runtime acceptance is external evidence, not a CI speed assertion. | `tests/test_qaoa.py tests/test_cli.py tests/test_baseline_cli.py -q` |
| S7 / AC-3, AC-7 | `tests/test_gpu_environment.py::test_single_aer_provider_selection`, `tests/test_qaoa.py::test_cpu_gpu_provider_versions`; `tests/test_qaoa_gpu.py::test_real_noisy_gpu_work_and_accounting` | Platform/provider fixtures independently require only GPU Aer on Linux x86_64, CPU Aer elsewhere, engine version0.18.2 and correct metadata with no CPU distribution installed. Clean locked sync retains provider. GPU integration uses a tiny two-qubit diagonal Hamiltonian, K=1, 8/8 shots: actual GPU/statevector/double/full noise, 3 objective calls, 32 total shots, 8 final counts; independently recompute mean from returned labels. Exercise standard and batched GPU modes. Run in strict mode `QURESAL_REQUIRE_GPU=1`: absent GPU fails, never skips. General CPU-only CI may skip only the explicitly marked hardware integration tests, which cannot satisfy acceptance. | Current dependency selection installs CPU-only Aer; provider metadata assumes CPU distribution; execution has no GPU path. Host access is separately diagnosed, not manufactured as behavioral Red. | `tests/test_gpu_environment.py tests/test_qaoa.py -q -k 'provider or versions'`; strict integration: `QURESAL_REQUIRE_GPU=1 uv run --locked pytest tests/test_qaoa_gpu.py -q` |

- [x] **S1 Red → Green → Refactor:** add validation/reference tests; extend
  `qaoa.py` config with strict contracts; centralize option validation if useful.
- [x] **S2 Red → Green → Refactor:** add independent compile/option tests;
  pass settings with exact synthesis/double precision; preserve route-dependent
  noise and all current safeguards; isolate option building if it simplifies code.
- [x] **S3 Red → Green → Refactor:** test capability failures and metadata;
  implement required GPU/default and explicit CPU selection, standard/batched
  settings and diagnostics, then adapter regressions;
  retain existing identifiers and latest-job compatibility view.
- [x] **S4 Red → Green → Refactor:** add both-runner propagation/help/error
  tests; extend shared CLI helper; derive omitted defaults from QaoaConfig.
- [x] **S5 Red → Green → Refactor:** test deterministic benchmark scheduling,
  bounded children and selection/report math; implement minimal standalone
  orchestrator; separate pure selection from process management if useful.
- [x] **S6 Red → Green → Refactor / measured acceptance:** run R4 only after
  implementation authorization and preceding correctness checks; record all
  measurements and exact tuple. If successful, test and set defaults; rerun
  affected regressions. If unsuccessful, retain GPU selection/reference knobs
  and visible open AC-5.
- [x] **S7 Red → Green → Refactor / environment verification:** first test
  provider selection/version discovery, then update platform-specific Aer
  dependencies and lock while preserving other direct versions; verify clean
  sync and diagnose agent GPU access separately from the user's working host.
  Record concrete access changes and separately reviewed system actions if
  necessary. Once S1–S3 exist, run strict real GPU integration in both modes.
  Use energy `5 + z0 + 0.5*z1 + 0.25*z0*z1`, `zi=1-2*bi`, qubit0 rightmost,
  for an independent sample-mean check (absolute tolerance 1e-10); do not use
  the engine's own energy method to derive the expected value.
  Centralize provider discovery if useful; rerun exact noise-filter regressions.
- [x] Update `docs/api/qaoa.md`, `docs/api/cli.md`, `docs/api/baselines.md`,
  `docs/api/README.md`, `README.md` and `PROBLEM_STATEMENT.md` wherever CPU/fixed
  defaults are described; preserve historical spec005 evidence. API pages must
  describe only implemented behavior and qualify any observed runtime claims.
- [x] Establish the existing baseline after approval; `uv sync --locked`,
  full pytest, Ruff check/format check and `git diff --check`; no dependency
  changes merely to run checks. The deliberate R3 GPU dependency/lock changes
  are feature work, not a check-environment workaround. Apply and disclose
  repository fallback if needed; it cannot replace actual GPU acceptance.
- [x] Self-review actual diff against this spec, including stochastic claims,
  benchmark resource caps and compatibility; no separate agent was requested.
- [x] Record actual Red/Green/refactor evidence, acceptance evidence and the
  complete task-specific changed-file tree.

## Verification evidence

All observations below were obtained after explicit implementation approval.
The chronological record retains initial failures, debugging and corrections.

| Slice / AC | Observed Red | Green / refactor and regression evidence |
| --- | --- | --- |
| S1 / AC-1 | 17 focused config/execution failures: new fields/options and capability errors absent. | Config/reference/propagation tests pass in the final 424-test regression; explicit CPU reference and omitted-limit resolution retained. No additional validation refactor required. |
| S2 / AC-2 | Fixed compilation/parallel settings fail new propagation assertions. | 16 independent ideal probability/native-gate cases cover levels 0–3, two routing seeds and two angle points. Existing exact noise, physical mapping, work/count and deadline cases pass. Shared private preparation/execution helpers serve optimizer and probes. |
| S3 / AC-3 | Missing GPU selection/diagnostics; real GPU tests additionally exposed constructor rejection of target_gpus. | Run-option correction verified on real GPU in standard/batched modes; capability failure, requested/resolved/first/latest metadata and no-fallback tests pass. |
| S4 / AC-1, AC-3 | Both new CLI tests reject the missing flags. | Both shared-control tests and full CLI regressions pass; defaults/help derive from QaoaConfig. Cross-process comparison retains assertions using explicit unbranched CPU execution. |
| S5 / AC-4 | 3 intended missing-benchmark-module errors; later 2 independent safety failures for exited-child termination and failed process launch. | All 6 benchmark tests pass, including deterministic ranking, budget/termination, selection boundaries, finite output and overwrite protection. Separate pure selection/process management; suppress only ProcessLookupError during cleanup and retain launch failures. |
| S6 / AC-5, AC-6 | test_selected_execution_defaults fails for level 1/thread 1/sampling=False versus the measured winner. | Adopt level 2/thread 2/sampling=True. Full config matches the independently saved accepted candidate after resolving omitted limits. 424-test regression and strict fresh-environment GPU integration pass. |
| S7 / AC-3, AC-7 | 4 provider tests fail: CPU-only dependency/range and missing provider discovery. | GPU-only distribution on target platform, CPU distribution elsewhere; provider tests pass. Clean locked installation and real standard/batched GPU tests pass. No unrelated setup/syntax error counted as Red. |

| Criterion | Evidence | Observed result |
| --- | --- | --- |
| AC-1 | Config validation/reference/default tests; both runner simulation-control tests; help regressions | Passed |
| AC-2 | Independent ideal probabilities; exact noise/source preservation; controlled optimizer/deadline/count tests; real CPU/GPU paths | Passed; unchanged mathematical encoding, workload, double precision and full applicable noise |
| AC-3 | GPU capability/error/metadata tests and real returned Aer diagnostics | Passed; actual GPU/statevector, two state-update threads, one parallel shot, 2048-MiB configured Aer memory, branching/fusion; no fabricated missing diagnostics |
| AC-4 | 6 deterministic benchmark tests plus full saved JSON | Passed; 28 trials retained, screening 195.004345 s, overall 1140.018058 s <1800 s |
| AC-5 | Three paired complete CPU/GPU QAOA calls, report and exact adopted tuple below | Passed; GPU 40.151089/49.173876/49.352144 s, all final, 51 objectives and 7552 shots each; GPU median 49.173876 s < CPU 278.919250 s |
| AC-6 | Current API/CLI/research docs, repository gates and self-review | Passed |
| AC-7 | Fresh locked environment plus strict real GPU integration | Passed; GPU Aer 0.18.2 only, real RTX 4050 access, standard/batched tests 2 passed with strict hardware required |

| Repository check | Observed result |
| --- | --- |
| `UV_CACHE_DIR=/tmp/quresal-uv-cache uv sync --locked` | Passed, GPU installation retained |
| `UV_PROJECT_ENVIRONMENT=/tmp/quresal-spec006-clean UV_CACHE_DIR=/tmp/quresal-uv-cache uv sync --locked` | Passed from an empty environment; Python 3.13.16, same locked direct package versions |
| `UV_CACHE_DIR=/tmp/quresal-uv-cache uv run --locked pytest` | 424 passed, 2 hardware-only skips, 1 existing deliberate routing-cap fixture warning in 63.53 s on Python 3.13.5 |
| `QURESAL_REQUIRE_GPU=1 UV_PROJECT_ENVIRONMENT=/tmp/quresal-spec006-clean UV_CACHE_DIR=/tmp/quresal-uv-cache uv run --locked pytest tests/test_qaoa_gpu.py -q` | 2 passed in 9.83 s in the GPU-accessible context; hardware skips did not establish acceptance |
| `uv run --locked ruff check .` | Passed |
| `uv run --locked ruff format --check .` | Passed, 53 files formatted |
| `git diff --check` | Passed; task-only untracked additions also checked separately |

Self-review: checked the actual task diff against AC-1–AC-7, native physical
noise/measurement mapping, resource/work preservation, report truthfulness,
provider installation, timing boundaries and subprocess cleanup. Two process
error-path findings were fixed with independent Red/Green evidence. A temporary
duplicate-keyword error while editing a test was corrected and is not Red
behavioral evidence. No unresolved implementation finding remains. No separate
agent review is claimed.

## Completion and limitations

All seven acceptance criteria are satisfied; status is Accepted following the
user's explicit acceptance on 2026-12-06. The GPU target is observed for this saved dataset,
RTX 4050 Mobile and recorded environment, not a universal speed/quality guarantee.
Sampling distributions can change with compilation/layout and execution settings.
GPU Aer's CPU branching path exhibited cross-process count variability despite
identical seeds/circuits; an explicit unbranched profile was repeatable in the
observed checks. Configured Aer/per-state memory is not peak RSS/VRAM usage.
Quantum hardware execution and heuristic quality guarantees remain out of scope.

Starting workspace contained 24 tracked modifications, two tracked deletions
and ten untracked files from prior work, including spec005 and the quantum
implementation/API/tests. Those are pre-existing changes. The starting inventory
was recorded at `/tmp/quresal-spec006-start.json`; this drafting task adds only
this spec and does not modify those files. Subsequent implementation must take
its own starting inventory and distinguish any contributions to shared files.

## Implementation record — 2026-12-06

- User approved the complete plan in chat. Implementation starting hashes/status
  are in `/tmp/quresal-spec006-implementation-start.json`; the spec itself was
  already present at this implementation checkpoint.
- Baseline: `UV_CACHE_DIR=/tmp/quresal-uv-cache uv sync --locked` passed;
  `uv run --locked pytest` **378 passed, 1 existing fixture warning in 58.18 s**.
- S7 Red: `pytest tests/test_gpu_environment.py -q`: **4 failed**, incorrect
  CPU-only dependency selection/range and missing provider discovery. Green:
  **4 passed** after platform markers and CPU/GPU provider discovery.
- Ordinary-context dependency resolution failed DNS; the approved network/GPU
  execution context resolved the lock and installed GPU Aer 0.18.2 plus its
  CUDA 12 dependencies. Existing package versions were retained; CPU Aer was
  removed, not overlaid. `uv sync --locked` passed. Accessible-context provider
  inspection reports only `qiskit-aer-gpu`, engine 0.18.2, devices CPU/GPU.
- S1–S3 Red: focused new execution tests **17 failed**, missing config fields,
  propagation and GPU capability errors. Green focused/core/provider suite:
  **49 passed, 1 existing fixture warning in 17.21 s**. Existing optimizer,
  count, exact noise and deadline checks remained passing. Shared preparation
  and execution helpers replace the duplicated optimizer/probe path.
- Independent ideal compilation checks and strict real GPU integration added;
  results pending below. No performance benchmark budget has been consumed yet.
- Independent ideal/core/provider checks: **65 passed, 1 existing warning**.
  Strict GPU integration initially exposed Aer 0.18.2 documenting `target_gpus`
  but rejecting it as a constructor option. Its installed compiler accepts it
  as a run option; move it there, preserving the explicit single-GPU target.
  Strict real standard/batched GPU tests then **2 passed in 6.87 s**.
- S4 Red: both new CLI-control tests failed on missing flags. Green full CLI
  suites **62 passed in 41.06 s**. S5 Red: benchmark module absent (3 intended
  missing-component errors); Green **3 passed** for selection/work boundaries,
  bounded child termination, finite reports and overwrite protection.
- First full regression: **419 passed, 2 hardware skips, 1 failed**. The failure
  exposed cross-process shot-branching variability in GPU Aer's CPU build:
  independently captured circuits/layout/configuration/seeds were identical,
  but sampled counts differed; fixed Python hash seed did not remove it.
  Three explicit unbranched CPU runs produced identical counts. Retain all
  CLI-equivalence assertions and exercise that explicit repeatable profile;
  document branching reproducibility limits rather than claim general seeded
  cross-process equality. This is not a change to noise/workload or benchmark
  acceptance, and the original branching CPU reference remains unchanged.

### Completed bounded performance acceptance

Command, executed in the GPU-accessible context:

```bash
UV_CACHE_DIR=/tmp/quresal-uv-cache uv run --locked python scripts/benchmark_qaoa.py data/selective_mckp_4x2.json --output docs/specs/evidence/006-qaoa-benchmark.json
```

[Full self-contained report](evidence/006-qaoa-benchmark.json), 9,269,567 bytes;
SHA-256 `771b63301994fe45082afd9aa3f3c92476f81ea6ba1411a58d2f1dd829085f30`.
Report creation exited 0 with accepted=true. Total benchmark time 1140.018058 s
(19.00 minutes); screening 195.004345 s. All28 trials completed, including
22 probes and six complete calls. Dependency/access setup and correctness
tests were separate from the performance budget; no second tuning run occurred.

Adopted exact execution profile: GPU, compilation level 2, threads=2,
parallel_shots=1, branching=True, terminal sampling=True, fusion_max_qubit=3,
gpu_batched_shots=False. Public omitted shot/batch values remain None and
resolve to1/False. GPU batching is implemented and hardware-tested but was
slower in these screened cases. No workload/noise/precision/cap change was used.

| Solver seed | CPU method seconds | GPU method seconds | Paired speedup | GPU feasible final shots | GPU best feasible profit |
| --- | --- | --- | --- | --- | --- |
| 7 | 241.601006 | 40.151089 | 6.0173× | 36/1024 | 26 |
| 11 | 278.919250 | 49.173876 | 5.6721× | 9/1024 | 34 |
| 19 | 279.731006 | 49.352144 | 5.6681× | 39/1024 | 34 |

Median CPU/GPU method times 278.919250/49.173876 s: 5.6721× median speedup.
Every full call completed final sampling, all 51 objective evaluations and
7552 shots, without timeout/error, at16 logical/active/simulated qubits.
GPU first/latest actual metadata reports GPU statevector, parallel_state_update=2,
parallel_shots=1, target_gpus=[0], full Kraus noise, configured 2048 MiB memory,
enabled branching and three-qubit fusion. Per-state required memory 1 MiB is
not whole-process/VRAM peak usage. Snapshot hashes are retained for every trial.
These CPU references are CPU QAOA runtime references, not certified HiGHS
solutions. Reported feasible profits are heuristic observations.

### Final implementation verification

- S6 Red: `uv run --locked pytest tests/test_qaoa.py::test_selected_execution_defaults -q`
  failed because reference level 1/thread 1/sampling=False did not match the
  independently recorded winning level 2/thread 2/sampling=True. Green after
  adopting the measured profile: core/benchmark suite 68 passed; final full
  regression 424 passed, 2 ordinary-context hardware skips, 1 existing warning.
- Self-review S5 additions: `pytest tests/test_benchmark_qaoa.py -q -k
  'exit_race or failed_worker_launch'`: Red 2 failed on uncaught exited-child
  race and launch failure. Preserve both trials and safely reap/suppress only
  an already-exited process; Green all 6 benchmark tests, then full regression.
  Successful trial execution/selection math is unchanged from the saved run.
- Clean `/tmp/quresal-spec006-clean` install selected Python 3.13.16 and the
  same locked direct dependency versions, GPU Aer 0.18.2 and CUDA 12 providers.
  Strict real GPU tests from that fresh environment: 2 passed in 9.83 s.
  Original implementation/regression/benchmark environment remains Python 3.13.5.
- Host driver/system configuration did not need repair. GPU access works from
  the permitted external execution context and its benchmark/test subprocesses.
  The user's working host terminal was preserved; ordinary restricted-context
  hardware skips are explicitly distinct from strict acceptance evidence.
- Ruff lint, formatting (53 files), diff whitespace, local documentation links,
  unchanged dataset hash and task-only inventory checks passed. Final self-review
  found no remaining blocker. The user subsequently accepted the spec on
  2026-12-06; see the acceptance closeout below.
- Final implementation inventory compared with the recorded starting hashes:
  21 repository files, 16 modified and 5 added. All other pre-existing files
  retain their starting hashes; no task deletion/rename or dataset change.
  Modified shared files retain the earlier QAOA replacement work; this phase
  adds GPU dependencies/controls, shared execution/diagnostics, benchmark and
  acceptance tests, measured defaults and their documentation.

### Acceptance closeout — 2026-12-06

- User message: “Accept the current spec. Do the remaining work.” Status
  changed from Implemented to Accepted. All implementation checklist items
  and AC-1–AC-7 were already complete; no implementation task remains.
- Rechecked the saved benchmark's SHA-256 against the recorded evidence,
  accepted summary, three GPU method times below 60 seconds, and total
  benchmark elapsed time below 1800 seconds. No additional performance trial
  was required or run. Existing full regression and strict GPU evidence above
  remain the implementation verification; this closeout changes documentation only.
- The later proposed 96-run small-instance research experiment is separate
  from this saved-dataset optimization spec and has not been executed as part
  of its acceptance. No experiment-runner behavior or workload is added here.
- Closeout self-review: only acceptance/status records changed; implementation,
  benchmark evidence and all pre-existing workspace edits are preserved.
  Starting closeout hashes are in `/tmp/quresal-spec006-acceptance-start.json`.
