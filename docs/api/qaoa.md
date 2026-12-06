# Local noisy QAOA

Source: [qaoa.py](../../src/quresal/qaoa.py). Related:
[Ising](ising.md), [allocation comparisons](baselines.md), [CLI](cli.md).

## Public interface

```python
from quresal.qaoa import QaoaConfig, QaoaResult, solve_qaoa

result = solve_qaoa(hamiltonian, config=QaoaConfig(), seed=7)
```

`solve_qaoa(hamiltonian: IsingHamiltonian, *, config=None, seed=7,
deadline=None) -> QaoaResult` is generic Ising execution. It returns samples,
not an allocation or optimality certificate. The optional deadline is an
absolute `time.perf_counter()` value; the earlier of it and the configured
whole-call deadline applies.

Frozen `QaoaConfig` fields:

| Field | Default | Contract |
| --- | --- | --- |
| depth | 1 | Positive integer layers |
| iterations | 25 | Positive integer SPSA iterations; zero rejected |
| shots | 128 | Positive integer per objective evaluation |
| final_shots | 1024 | Positive integer in separate final population |
| learning_rate / perturbation | 0.1 / 0.1 | Positive finite initial SPSA magnitudes |
| initial_point | None | Optional finite Python tuple of length 2*depth |
| time_limit_s | 300.0 | Positive finite cooperative seconds |
| max_active_qubits | 20 | Positive integer <=156, including routing qubits |
| max_memory_mb | 2048 | Positive integer Aer memory limit in MiB |
| threads | 2 | Positive integer Aer thread limit |
| simulator_device | GPU | Exactly CPU or GPU; unavailable devices raise execution errors |
| optimization_level | 2 | Integer 0–3; exact compilation, no approximate synthesis |
| parallel_shots | None | Positive int <= threads, or omitted profile cap bounded by threads |
| shot_branching_enable | True | Strict Boolean; shared noisy trajectory states |
| shot_branching_sampling_enable | True | Strict Boolean; requires branching |
| fusion_max_qubit | 3 | Integer 2–5 |
| gpu_batched_shots | None | Boolean or None; resolves False on CPU, selected profile value on GPU |

Booleans are rejected as numeric settings. Seed must be a Python integer in
[0,2**31-2]. Invalid configuration, deadlines, operators or samples raise errors.
The execution fields above are available through both CLIs. Other advanced
algorithm/resource fields remain Python-only. `resolved_execution()` returns
resolved `parallel_shots` and `gpu_batched_shots`; requested fields stay intact.
Explicit batching with CPU or enabled branching is invalid. Numeric values
are not accepted for Boolean fields. GPU is the default even on hosts without
GPU access; select `QaoaConfig(simulator_device="CPU")` explicitly there.
Disable both branching and terminal sampling before enabling GPU batching.

`QaoaResult` contains `counts`, `sampled_parameters`, `mean_energy`,
`timed_out`, `sample_source` and `metadata`. Counts map logical-register
strings (qubit 0 rightmost) to positive integer multiplicities. Mean energy is
independently recomputed in the original Ising/QUBO energy scale. An empty
timeout has {}, null parameters/mean/source. Containers are not deeply immutable.

`build_qaoa_circuit(hamiltonian, depth)` constructs the unmeasured logical
Qiskit QAOA circuit, also useful for independent ideal circuit checks.

## Algorithm and noise

Use Qiskit's QAOA circuit builder, uniform initial state, X mixer, mean
normalized penalized energy and first-order Qiskit SPSA. Initial angles are
grouped [all betas, all gammas], sampled uniformly from [0,pi) and [0,2pi),
or supplied explicitly. Parameter names are bound explicitly; optimizer angles
remain unconstrained.

For zero-based iteration k, learning rate is a/(k+1)^0.602 and perturbation
c/(k+1)^0.101. There is one perturbation pair, no automatic calibration,
blocking, second-order update or averaging. Final measurement uses the last
iterate. The optimizer makes a final objective call: ordinary uninterrupted
execution has 2K+1 objective evaluations plus one final measurement.
Defaults therefore request 51 objective evaluations and 7552 total shots.

A constant-only Hamiltonian skips SPSA and samples the configured circuit at its
initial angles with final_shots, explicitly labeling the shortcut.

The pinned `qiskit-ibm-runtime==0.52.1` supplies the packaged offline FakeKingston
snapshot. Aer uses double-precision noisy statevector trajectories on the
requested GPU or CPU, matching native gates,
physical connectivity and backend-derived gate/readout/relaxation noise.
There are no account lookups, snapshot refreshes or remote jobs.

Branching, terminal sampling, fusion width and GPU shot batching are configurable.
GPU batching requires branching/sampling off, uses a 16-active-qubit eligibility
threshold and disables cuStateVec. Single-GPU jobs explicitly target device 0
through Aer's run options; unavailable batching diagnostics are not invented.
Above the eligibility threshold Aer uses its normal execution path and metadata
marks batching ineligible. After routing, serialize only noise channels wholly on active
physical sites. Their addresses, complete channels, default errors and custom
relaxation passes are preserved. This optimization uses isolated, regression-tested
Aer 0.18.2 internal maps; review it when changing Aer versions. Simulation remains
statevector with the configured thread/memory limits and full applicable noise.

Compile the measured parameterized circuit once at the selected optimization level with
seeded automatic layout/routing. Preserve logical classical-register positions.
Record physical layout/measurements, gate counts, snapshot hashes and versions.
Logical and routed active qubit caps are checked before sampling; Aer removes
idle target positions instead of allocating a 156-qubit state. Memory settings
limit Aer, not the whole process. Resource/backend errors never trigger an
ideal simulator or classical fallback.

Separate seed streams control initialization, SPSA, routing and each simulation.
Repeatability is bounded to the same locked environment and execution profile.
GPU Aer's CPU shot-branching path showed different sampled counts in separate
processes despite identical circuits and seeds; use an explicitly unbranched
CPU profile for repeatable cross-process checks. No cross-device/profile seeded
count equality is promised. Qiskit's SPSA uses
its per-run seeded global RNG; simultaneous in-process optimizer independence
and cross-platform bitwise reproducibility are not promised.

## Deadlines and diagnostics

Deadlines include preparation, compilation, objective calls and final sampling.
Checks occur around stages/jobs, not inside an in-flight backend call.
An overrun is measured and may exceed the configured seconds.

A completed final batch has source `final`, even when it finishes after the
deadline (then timed_out=True). Without a final batch, retain the completed
objective batch with lowest measured mean energy; earliest completion wins ties.
Label `optimization_partial` and use its actual count denominator. Do not pool
objective batches. Before any completed measurement, report no population.

Metadata records requested/actual work, initial/final parameters, objective
history (parameters, means, seeds and shot counts), resource/layout/noise
diagnostics and stage timings. Only the reported population's full counts are
retained. Objective execution time is nested in optimization wall time.
Requested configuration, resolved execution/run options, compilation settings,
available devices/methods and first/latest actual Aer diagnostics are retained.
`aer_execution` remains the latest-job view; `first_aer_execution` is the first
completed job. The existing backend/target labels remain `aer_statevector` /
`fake_kingston`; `simulator_device` identifies CPU/GPU separately. Provider
metadata identifies the actual installed distribution, imported engine version,
module location and CUDA package versions. Single-state memory diagnostics
are not whole-process peak memory measurements.

Tiny real noisy execution and independent ideal analytical tests validate
mechanics, not guaranteed solution quality. Saved-sample resource acceptance
and complete verification evidence are recorded in spec 005.

## GPU setup and benchmarking

Locked installation selects `qiskit-aer-gpu==0.18.2` on Linux x86_64 and
`qiskit-aer==0.18.2` elsewhere; the distributions must never be co-installed.
GPU Aer also supports explicit CPU execution. Its CUDA 12 runtime dependencies
are locked independently of the system toolkit. A working NVIDIA driver and
device access from the calling process/subprocesses are required. No host driver
change follows merely from a restricted execution context hiding device nodes.

`scripts/benchmark_qaoa.py DATASET --output NEW_JSON` accepts the unchanged saved
4x2 sample. It runs serial isolated probes and complete calls within a fixed
1800-second elapsed budget, with at most 480 seconds screening. Installation
and access setup are separate; per-call CUDA/backend startup is timed. It never
overwrites output. Interrupted children are labeled, not treated as populations.
Three paired CPU-reference/GPU-candidate calls use seeds 7/11/19. Acceptance
requires actual GPU, all 51 objective evaluations/7552 shots, a final population,
no timeout/error, each complete GPU method time <60 s, and a lower GPU median.
The JSON retains hardware/input/provider/snapshot provenance, all trials and
paired timings. See [spec 006](../specs/006-optimize-qaoa-simulation.md) for
TDD, actual benchmark results and limitations; probe timings are not acceptance.

The measured GPU profile is compilation level 2, two threads, one parallel
shot, branching and terminal sampling enabled, fusion width 3 and GPU batching
disabled. The complete GPU method times for seeds 7/11/19 were 40.1511,
49.1739 and 49.3521 seconds on the RTX 4050 Mobile (6 GB), with all 7552 shots
and 51 objective evaluations per run. CPU reference times were 241.6010,
278.9192 and 279.7310 seconds. The benchmark took 1140.02 seconds overall.
These are saved-input/hardware observations, not a general runtime or quality
guarantee. [Full report](../specs/evidence/006-qaoa-benchmark.json).

Strict real GPU integration:

```bash
QURESAL_REQUIRE_GPU=1 uv run --locked pytest tests/test_qaoa_gpu.py -q
```

Missing hardware fails in strict mode. Ordinary
CPU-only test runs may skip only hardware integration; such skips do not satisfy
GPU acceptance.
