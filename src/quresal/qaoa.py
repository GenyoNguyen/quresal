"""Generic bounded QAOA sampling with a local FakeKingston noise snapshot."""

from __future__ import annotations

import hashlib
import importlib.metadata
import time
from copy import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from qiskit import transpile
from qiskit.circuit.library import qaoa_ansatz
from qiskit_algorithms.optimizers import SPSA
from qiskit_algorithms.utils import algorithm_globals

from .ising import IsingHamiltonian, finite


class _DeadlineExceeded(TimeoutError):
    """Internal cooperative deadline, not a simulator failure."""


@dataclass(frozen=True)
class QaoaConfig:
    depth: int = 1
    iterations: int = 25
    shots: int = 128
    final_shots: int = 1024
    learning_rate: float = 0.1
    perturbation: float = 0.1
    initial_point: tuple[float, ...] | None = None
    time_limit_s: float = 300.0
    max_active_qubits: int = 20
    max_memory_mb: int = 2048
    threads: int = 2
    optimization_level: int = 2
    simulator_device: str = "GPU"
    parallel_shots: int | None = None
    shot_branching_enable: bool = True
    shot_branching_sampling_enable: bool = True
    fusion_max_qubit: int = 3
    gpu_batched_shots: bool | None = None

    def __post_init__(self):
        for name in (
            "depth",
            "iterations",
            "shots",
            "final_shots",
            "max_active_qubits",
            "max_memory_mb",
            "threads",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_active_qubits > 156:
            raise ValueError("max_active_qubits must be <=156")
        if (
            type(self.optimization_level) is not int
            or not 0 <= self.optimization_level <= 3
        ):
            raise ValueError("optimization_level must be integer 0–3")
        if self.simulator_device not in ("CPU", "GPU"):
            raise ValueError("simulator_device must be CPU or GPU")
        if self.parallel_shots is not None and (
            type(self.parallel_shots) is not int
            or not 1 <= self.parallel_shots <= self.threads
        ):
            raise ValueError("parallel_shots must be positive integer <= threads")
        for name in ("shot_branching_enable", "shot_branching_sampling_enable"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be bool")
        if self.shot_branching_sampling_enable and not self.shot_branching_enable:
            raise ValueError("shot branching sampling requires branching")
        if (
            type(self.fusion_max_qubit) is not int
            or not 2 <= self.fusion_max_qubit <= 5
        ):
            raise ValueError("fusion_max_qubit must be integer 2–5")
        if (
            self.gpu_batched_shots is not None
            and type(self.gpu_batched_shots) is not bool
        ):
            raise ValueError("gpu_batched_shots must be bool or None")
        if self.gpu_batched_shots and self.simulator_device != "GPU":
            raise ValueError("gpu_batched_shots requires GPU")
        if (
            self.resolved_execution()["gpu_batched_shots"]
            and self.shot_branching_enable
        ):
            raise ValueError("GPU batching requires branching disabled")
        for name in ("learning_rate", "perturbation", "time_limit_s"):
            if not finite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive finite numeric")
        if self.initial_point is not None and (
            not isinstance(self.initial_point, tuple)
            or len(self.initial_point) != 2 * self.depth
            or not all(finite(x) for x in self.initial_point)
        ):
            raise ValueError("initial_point must be a finite length-2p tuple")

    def resolved_execution(self):
        """Resolve omitted limits without changing explicit requested values."""
        return dict(
            parallel_shots=self.parallel_shots
            if self.parallel_shots is not None
            else min(self.threads, 1),
            gpu_batched_shots=(
                self.gpu_batched_shots if self.gpu_batched_shots is not None else False
            ),
        )


@dataclass(frozen=True)
class QaoaResult:
    counts: dict[str, int]
    sampled_parameters: tuple[float, ...] | None
    mean_energy: float | None
    timed_out: bool
    sample_source: str | None
    metadata: dict = field(default_factory=dict)


def build_qaoa_circuit(hamiltonian: IsingHamiltonian, depth: int):
    """Return an unmeasured logical circuit with explicit beta/gamma names."""
    hamiltonian.__post_init__()  # Revalidate contained mutable Qiskit operator.
    if type(depth) is not int or depth < 1:
        raise ValueError("depth must be positive integer")
    return qaoa_ansatz(hamiltonian.operator, reps=depth)


def _snapshot():
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeKingston

    device = FakeKingston()
    hashes = {}
    for name in ("conf_filename", "props_filename"):
        filename = getattr(device, name)
        hashes[filename] = hashlib.sha256(
            (Path(device.dirname) / filename).read_bytes()
        ).hexdigest()
    return device, AerSimulator, hashes


def _aer_provider():
    """Describe the distribution actually supplying the shared Aer module."""
    import qiskit_aer

    providers = []
    for name in ("qiskit-aer", "qiskit-aer-gpu"):
        try:
            providers.append((name, importlib.metadata.version(name)))
        except importlib.metadata.PackageNotFoundError:
            pass
    if len(providers) != 1:
        raise RuntimeError("Install exactly one CPU or GPU Aer distribution")
    cuda = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata["Name"]
        if name and name.startswith(
            ("nvidia-", "cuquantum", "custatevec", "cutensornet")
        ):
            cuda[name] = distribution.version
    return dict(
        name=providers[0][0],
        version=providers[0][1],
        engine_version=qiskit_aer.__version__,
        module_path=qiskit_aer.__file__,
        cuda_versions=cuda,
    )


def _active_noise_model(noise_model, active):
    """Retain exact physical channels on routed sites, without renumbering.

    Aer 0.18.2 serializes and initializes the complete model on every job.
    Isolate access to its pinned internal maps here to avoid a deprecated,
    lossy dictionary round trip. Error objects, default errors and custom
    relaxation passes are preserved; the source model is never modified.
    """
    active = set(active)
    trimmed = copy(noise_model)
    local = {
        name: {qs: error for qs, error in errors.items() if set(qs) <= active}
        for name, errors in noise_model._local_quantum_errors.items()
    }
    trimmed._local_quantum_errors = {
        name: errors for name, errors in local.items() if errors
    }
    trimmed._local_readout_errors = {
        qs: error
        for qs, error in noise_model._local_readout_errors.items()
        if set(qs) <= active
    }
    trimmed._noise_qubits = {
        q
        for errors in trimmed._local_quantum_errors.values()
        for qs in errors
        for q in qs
    } | {q for qs in trimmed._local_readout_errors for q in qs}
    return trimmed


def _counts(counts, width, shots):
    if (
        type(shots) is not int
        or shots < 1
        or not isinstance(counts, dict)
        or not counts
        or any(
            not isinstance(k, str)
            or len(k) != width
            or set(k) - {"0", "1"}
            or type(v) is not int
            or v < 1
            for k, v in counts.items()
        )
        or sum(counts.values()) != shots
    ):
        raise ValueError("invalid quantum counts or shot total")
    return dict(sorted(counts.items()))


def _package_versions():
    versions = {
        name: importlib.metadata.version(name)
        for name in ("qiskit", "qiskit-algorithms", "numpy", "qiskit-ibm-runtime")
    }
    provider = _aer_provider()
    versions["qiskit-aer"] = provider["engine_version"]
    versions[provider["name"]] = provider["version"]
    return versions


def _stage(metadata, key, function):
    begin = time.perf_counter()
    try:
        return function()
    finally:
        metadata["timings"][key] = (
            metadata["timings"].get(key, 0.0) + time.perf_counter() - begin
        )


@dataclass
class _Execution:
    simulator: object
    compiled: object
    hamiltonian: IsingHamiltonian
    config: QaoaConfig


def _prepare_execution(hamiltonian, config, routing_seed, metadata, check):
    """One exact preparation path for optimizer calls and fixed-angle probes."""
    check()

    def prepare():
        device, simulator_class, hashes = _snapshot()
        capabilities = simulator_class()
        devices = list(capabilities.available_devices())
        methods = list(capabilities.available_methods())
        metadata["capabilities"] = dict(devices=devices, methods=methods)
        if config.simulator_device not in devices or "statevector" not in methods:
            raise RuntimeError(
                f"{config.simulator_device} statevector execution unavailable; "
                "install the locked Aer provider and check GPU device access/"
                "CUDA libraries"
            )
        resolved = config.resolved_execution()
        options = dict(
            method="statevector",
            device=config.simulator_device,
            precision="double",
            max_memory_mb=config.max_memory_mb,
            max_parallel_threads=config.threads,
            max_parallel_experiments=1,
            max_parallel_shots=resolved["parallel_shots"],
            enable_truncation=True,
            shot_branching_enable=config.shot_branching_enable,
            shot_branching_sampling_enable=config.shot_branching_sampling_enable,
            fusion_enable=True,
            fusion_max_qubit=config.fusion_max_qubit,
            batched_shots_gpu=resolved["gpu_batched_shots"],
            batched_shots_gpu_max_qubits=16,
            cuStateVec_enable=False,
        )
        simulator = simulator_class.from_backend(device, **options)
        metadata.update(
            snapshot=hashes,
            simulator_device=config.simulator_device,
            aer_provider=_aer_provider(),
            execution_options=dict(**options, noise_scope="routed_physical_qubits"),
            noise_ideal=simulator.options.noise_model.is_ideal(),
        )
        if metadata["noise_ideal"]:
            raise ValueError("FakeKingston noise model unexpectedly ideal")
        return device, simulator

    device, simulator = _stage(metadata, "backend_setup_s", prepare)
    check()
    logical = _stage(
        metadata,
        "circuit_build_s",
        lambda: build_qaoa_circuit(hamiltonian, config.depth),
    )
    logical.measure_all()
    check()
    compiled = _stage(
        metadata,
        "transpile_s",
        lambda: transpile(
            logical,
            backend=device,
            optimization_level=config.optimization_level,
            approximation_degree=1.0,
            seed_transpiler=routing_seed,
            num_processes=1,
        ),
    )
    active = sorted(
        {
            compiled.find_bit(q).index
            for inst in compiled.data
            if inst.operation.name != "barrier"
            for q in inst.qubits
        }
    )
    measurements = [
        (
            compiled.find_bit(inst.qubits[0]).index,
            compiled.find_bit(inst.clbits[0]).index,
        )
        for inst in compiled.data
        if inst.operation.name == "measure"
    ]
    metadata.update(
        active_qubits=len(active),
        physical_qubits=active,
        layout=compiled.layout.final_index_layout(),
        measurements=[list(pair) for pair in measurements],
        circuit_depth=compiled.depth(),
        gate_counts=dict(compiled.count_ops()),
        compile_options=dict(
            optimization_level=config.optimization_level,
            approximation_degree=1.0,
            seed_transpiler=routing_seed,
            num_processes=1,
        ),
        gpu_batch_eligible=config.simulator_device == "GPU" and len(active) <= 16,
    )
    if len(active) > config.max_active_qubits:
        raise ValueError(
            f"routed active qubits {len(active)} exceed cap {config.max_active_qubits}"
        )
    if sorted(c for _, c in measurements) != list(
        range(hamiltonian.operator.num_qubits)
    ):
        raise ValueError("invalid routed logical measurement map")
    _stage(
        metadata,
        "backend_setup_s",
        lambda: simulator.set_options(
            noise_model=_active_noise_model(simulator.options.noise_model, active)
        ),
    )
    check()
    return _Execution(simulator, compiled, hamiltonian, config)


def _execute_population(execution, parameters, shots, seed, metadata, source):
    compiled, config = execution.compiled, execution.config
    named = {}
    for param in compiled.parameters:
        if param.name.startswith("β"):
            index = int(param.name.split("[")[1].rstrip("]"))
        elif param.name.startswith("γ"):
            index = config.depth + int(param.name.split("[")[1].rstrip("]"))
        else:
            raise ValueError("unexpected circuit parameter")
        named[param] = float(parameters[index])
    bound = compiled.assign_parameters(named)
    # Aer 0.18.2 accepts target_gpus in AerConfig's run options, but omits it
    # from AerSimulator's constructor options despite documenting it there.
    run_options = {"target_gpus": [0]} if config.simulator_device == "GPU" else {}
    metadata["run_options"] = run_options
    result = _stage(
        metadata,
        f"{source}_execution_s",
        lambda: execution.simulator.run(
            bound, shots=shots, seed_simulator=seed, **run_options
        ).result(),
    )
    if not result.success:
        raise RuntimeError(str(result.status))
    width = execution.hamiltonian.operator.num_qubits
    counts = _counts(result.get_counts(), width, shots)
    actual = dict(result.results[0].metadata)
    metadata["simulation_qubits"] = int(actual["num_qubits"])
    if metadata["simulation_qubits"] > config.max_active_qubits:
        raise ValueError("Aer simulation qubits exceed active cap")
    if "device" in actual and actual["device"] != config.simulator_device:
        raise RuntimeError("Aer executed on an unexpected simulator device")
    metadata.setdefault("first_aer_execution", actual)
    metadata["aer_execution"] = actual
    mean = (
        sum(
            execution.hamiltonian.energy([int(b) for b in k[::-1]]) * v
            for k, v in counts.items()
        )
        / shots
    )
    if not finite(mean):
        raise ValueError("nonfinite sampled energy")
    return counts, tuple(float(x) for x in parameters), mean


def _probe_qaoa(hamiltonian, *, config, seed=7, shots=128):
    """Fixed-angle noisy probe; never optimizer or full-workload acceptance."""
    started = time.perf_counter()
    deadline = started + config.time_limit_s
    if hamiltonian.operator.num_qubits > config.max_active_qubits:
        raise ValueError("logical qubits exceed cap")
    streams = np.random.SeedSequence(seed).spawn(4)
    routing_seed = int(streams[2].generate_state(1)[0])
    job_seed = int(streams[3].spawn(1)[0].generate_state(1)[0])
    metadata = dict(config=asdict(config), versions=_package_versions(), timings={})

    def check():
        if time.perf_counter() >= deadline:
            raise _DeadlineExceeded("QAOA probe deadline expired")

    execution = _prepare_execution(hamiltonian, config, routing_seed, metadata, check)
    parameters = (0.2,) * config.depth + (0.3,) * config.depth
    counts, _, mean = _execute_population(
        execution, parameters, shots, job_seed, metadata, "probe"
    )
    metadata.update(
        wall_time_s=time.perf_counter() - started,
        counts=counts,
        mean_energy=mean,
        shots_completed=shots,
        parameters=list(parameters),
    )
    return metadata


def solve_qaoa(
    hamiltonian: IsingHamiltonian,
    *,
    config: QaoaConfig | None = None,
    seed: int = 7,
    deadline: float | None = None,
) -> QaoaResult:
    started = time.perf_counter()
    if not isinstance(hamiltonian, IsingHamiltonian):
        raise ValueError("hamiltonian must be IsingHamiltonian")
    hamiltonian.__post_init__()
    config = QaoaConfig() if config is None else config
    if not isinstance(config, QaoaConfig):
        raise ValueError("config must be QaoaConfig")
    config.__post_init__()
    if type(seed) is not int or not 0 <= seed <= 2**31 - 2:
        raise ValueError("seed must be integer in [0,2**31-2]")
    if deadline is not None and not finite(deadline):
        raise ValueError("deadline must be finite numeric")
    deadline = min(
        started + config.time_limit_s,
        deadline if deadline is not None else float("inf"),
    )
    width = hamiltonian.operator.num_qubits
    if width > config.max_active_qubits:
        raise ValueError(
            f"logical qubits {width} exceed cap {config.max_active_qubits}"
        )
    streams = np.random.SeedSequence(seed).spawn(4)
    seed_values = [int(s.generate_state(1)[0]) for s in streams[:3]]
    rng = np.random.default_rng(streams[0])
    initial = np.array(
        config.initial_point
        if config.initial_point is not None
        else tuple(rng.uniform(0, np.pi, config.depth))
        + tuple(rng.uniform(0, 2 * np.pi, config.depth)),
        dtype=float,
    )
    metadata = dict(
        config=asdict(config),
        seed=seed,
        seeds=dict(
            initialization=seed_values[0],
            spsa=seed_values[1],
            transpilation=seed_values[2],
        ),
        initial_parameters=initial.tolist(),
        final_parameters=None,
        versions=_package_versions(),
        backend="aer_statevector",
        device="fake_kingston",
        device_qubits=156,
        logical_qubits=width,
        active_qubits=None,
        simulation_qubits=None,
        physical_qubits=None,
        layout=None,
        measurements=None,
        noise_ideal=None,
        snapshot=None,
        circuit_depth=None,
        gate_counts=None,
        history=[],
        objective_evaluations=0,
        objective_attempts=0,
        iterations_completed=0,
        shots_completed=0,
        shots_attempted=0,
        constant_shortcut=not np.any(hamiltonian.operator.coeffs),
        optimizer_termination=None,
        timings=dict(
            backend_setup_s=0.0,
            circuit_build_s=0.0,
            transpile_s=0.0,
            optimization_s=0.0,
            objective_execution_s=0.0,
            final_execution_s=0.0,
        ),
    )
    best = final = None

    def check():
        if time.perf_counter() >= deadline:
            raise _DeadlineExceeded("QAOA cooperative deadline expired")

    def stage(key, function):
        begin = time.perf_counter()
        try:
            return function()
        finally:
            metadata["timings"][key] += time.perf_counter() - begin

    try:
        check()

        execution = _prepare_execution(
            hamiltonian, config, seed_values[2], metadata, check
        )

        def sample(parameters, shots, source):
            nonlocal best
            check()
            job_seed = int(streams[3].spawn(1)[0].generate_state(1)[0])
            metadata["shots_attempted"] += shots
            if source == "objective":
                metadata["objective_attempts"] += 1
            batch = _execute_population(
                execution, parameters, shots, job_seed, metadata, source
            )
            mean = batch[2]
            metadata["shots_completed"] += shots
            if source == "objective":
                metadata["objective_evaluations"] += 1
                metadata["history"].append(
                    dict(
                        parameters=list(batch[1]),
                        mean_energy=mean,
                        normalized_mean=(mean - hamiltonian.offset) / hamiltonian.scale,
                        seed=job_seed,
                        shots=shots,
                    )
                )
                if best is None or mean < best[2]:
                    best = batch
            else:
                metadata["final_seed"] = job_seed
            return batch

        def objective(parameters):
            batch = sample(parameters, config.shots, "objective")
            check()  # Complete population was retained even if this job overran.
            return (batch[2] - hamiltonian.offset) / hamiltonian.scale

        def completed(*args):
            metadata["iterations_completed"] += 1
            return False

        if metadata["constant_shortcut"]:
            point = initial
            metadata["optimizer_termination"] = "constant_hamiltonian"
        else:
            algorithm_globals.random_seed = seed_values[1]

            def schedule(magnitude, exponent):
                return lambda: (
                    magnitude / (k + 1) ** exponent for k in range(config.iterations)
                )

            optimizer = SPSA(
                maxiter=config.iterations,
                learning_rate=schedule(config.learning_rate, 0.602),
                perturbation=schedule(config.perturbation, 0.101),
                blocking=False,
                trust_region=False,
                last_avg=1,
                resamplings=1,
                second_order=False,
                termination_checker=completed,
            )
            outcome = stage(
                "optimization_s", lambda: optimizer.minimize(objective, initial)
            )
            point = outcome.x
            metadata["optimizer_termination"] = "iteration_limit"
            metadata["optimizer_reported_evaluations"] = outcome.nfev
        metadata["final_parameters"] = [float(x) for x in point]
        check()
        final = sample(point, config.final_shots, "final")
    except _DeadlineExceeded:
        metadata["optimizer_termination"] = "timeout"
    finished = time.perf_counter()
    timed_out = finished >= deadline
    population = final if final is not None else best
    metadata["wall_time_s"] = finished - started
    metadata["deadline_excess_s"] = max(0.0, finished - deadline)
    return QaoaResult(
        population[0] if population else {},
        population[1] if population else None,
        population[2] if population else None,
        timed_out,
        "final" if final else "optimization_partial" if best else None,
        metadata,
    )
