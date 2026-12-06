import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp, Statevector

from quresal.ising import IsingHamiltonian
from quresal.qaoa import QaoaConfig, build_qaoa_circuit, solve_qaoa


def hamiltonian(n=1, constant=False):
    return IsingHamiltonian(
        SparsePauliOp("Z" * n, coeffs=[0 if constant else 1]),
        5.0,
        1.0,
        tuple(f"x{i}" for i in range(n)),
    )


def test_one_qubit_probabilities():
    circuit = build_qaoa_circuit(hamiltonian(), 1)
    params = {
        p: np.pi / 4 if p.name.startswith("β") else -np.pi / 4
        for p in circuit.parameters
    }
    assert Statevector.from_instruction(
        circuit.assign_parameters(params)
    ).probabilities()[1] == pytest.approx(1, abs=1e-10)


@pytest.mark.parametrize("level", range(4))
@pytest.mark.parametrize("routing_seed", [7, 11])
@pytest.mark.parametrize("point", [(0.2, 0.3), (np.pi / 4, -np.pi / 4)])
def test_compilation_levels_preserve_logical_probabilities(level, routing_seed, point):
    from qiskit import QuantumCircuit, transpile
    from qiskit_ibm_runtime.fake_provider import FakeKingston

    target = FakeKingston()
    h = IsingHamiltonian(
        SparsePauliOp(["IZ", "ZI", "ZZ"], coeffs=[1, 0.5, 0.25]),
        5.0,
        1.0,
        ("a", "b"),
    )
    logical = build_qaoa_circuit(h, 1)

    def bind(circuit):
        return circuit.assign_parameters(
            {
                p: point[0] if p.name.startswith("β") else point[1]
                for p in circuit.parameters
            }
        )

    expected = Statevector.from_instruction(bind(logical)).probabilities()
    logical.measure_all()
    compiled = transpile(
        logical,
        backend=target,
        optimization_level=level,
        approximation_degree=1.0,
        seed_transpiler=routing_seed,
        num_processes=1,
    )
    active = sorted(
        {
            compiled.find_bit(q).index
            for inst in compiled.data
            if inst.operation.name != "barrier"
            for q in inst.qubits
        }
    )
    compact = QuantumCircuit(len(active))
    mapping = {}
    for inst in bind(compiled).data:
        if inst.operation.name == "barrier":
            continue
        physical = tuple(compiled.find_bit(q).index for q in inst.qubits)
        assert target.target.instruction_supported(inst.operation.name, physical)
        if inst.operation.name == "measure":
            mapping[compiled.find_bit(inst.clbits[0]).index] = active.index(physical[0])
        else:
            compact.append(inst.operation, [active.index(q) for q in physical])
    actual = np.zeros(4)
    for basis, probability in enumerate(
        Statevector.from_instruction(compact).probabilities()
    ):
        label = sum(((basis >> mapping[c]) & 1) << c for c in range(2))
        actual[label] += probability
    assert actual == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize(
    "name,value",
    [
        ("depth", 0),
        ("iterations", 0),
        ("shots", True),
        ("final_shots", -1),
        ("learning_rate", float("nan")),
        ("perturbation", 0),
        ("max_active_qubits", 157),
        ("max_memory_mb", 0),
        ("threads", 0),
        ("time_limit_s", float("inf")),
        ("initial_point", (0,)),
        ("initial_point", (float("nan"), 0)),
    ],
)
def test_config_validation(name, value):
    with pytest.raises(ValueError, match=name):
        QaoaConfig(**{name: value})


@pytest.mark.parametrize(
    "settings,field",
    [
        ({"optimization_level": 4}, "optimization_level"),
        ({"optimization_level": True}, "optimization_level"),
        ({"simulator_device": "auto"}, "simulator_device"),
        ({"parallel_shots": 0}, "parallel_shots"),
        ({"threads": 2, "parallel_shots": 3}, "parallel_shots"),
        ({"shot_branching_enable": 1}, "shot_branching_enable"),
        ({"shot_branching_sampling_enable": "yes"}, "shot_branching_sampling_enable"),
        (
            {"shot_branching_enable": False, "shot_branching_sampling_enable": True},
            "sampling",
        ),
        ({"fusion_max_qubit": 6}, "fusion_max_qubit"),
        ({"fusion_max_qubit": True}, "fusion_max_qubit"),
        ({"gpu_batched_shots": 1}, "gpu_batched_shots"),
        ({"simulator_device": "CPU", "gpu_batched_shots": True}, "gpu_batched_shots"),
        ({"gpu_batched_shots": True}, "branching"),
    ],
)
def test_execution_config_validation(settings, field):
    with pytest.raises(ValueError, match=field):
        QaoaConfig(**settings)


def test_reference_execution_profile():
    assert QaoaConfig().simulator_device == "GPU"
    config = QaoaConfig(
        simulator_device="CPU",
        optimization_level=1,
        threads=1,
        parallel_shots=1,
        shot_branching_enable=True,
        shot_branching_sampling_enable=False,
        fusion_max_qubit=3,
        gpu_batched_shots=False,
    )
    assert config.resolved_execution()["parallel_shots"] == 1
    assert not config.resolved_execution()["gpu_batched_shots"]
    assert (
        QaoaConfig(simulator_device="CPU", threads=1).resolved_execution()[
            "parallel_shots"
        ]
        == 1
    )


def test_selected_execution_defaults():
    import json
    from pathlib import Path

    report = json.loads(
        (
            Path(__file__).parents[1] / "docs/specs/evidence/006-qaoa-benchmark.json"
        ).read_text()
    )
    assert report["summary"]["accepted"]
    expected = report["candidate"]
    config = QaoaConfig()
    actual = {**config.__dict__, **config.resolved_execution()}
    assert actual == expected


def test_execution_options_propagate(simulated_jobs):
    result = solve_qaoa(
        hamiltonian(),
        config=QaoaConfig(
            iterations=1,
            simulator_device="CPU",
            optimization_level=3,
            threads=4,
            parallel_shots=2,
            shot_branching_enable=False,
            shot_branching_sampling_enable=False,
            fusion_max_qubit=4,
        ),
    )
    options = simulated_jobs["backend_options"]
    assert options["precision"] == "double"
    assert options["max_parallel_threads"] == 4
    assert options["max_parallel_shots"] == 2
    assert options["fusion_max_qubit"] == 4
    assert not options["shot_branching_enable"]
    assert simulated_jobs["compile_options"]["optimization_level"] == 3
    assert simulated_jobs["compile_options"]["approximation_degree"] == 1.0
    assert simulated_jobs["compiles"] == 1
    assert result.metadata["simulator_device"] == "CPU"


def test_gpu_capability_and_errors(simulated_jobs):
    simulated_jobs["devices"] = ("CPU",)
    with pytest.raises(RuntimeError, match="GPU.*unavailable"):
        solve_qaoa(hamiltonian())
    assert simulated_jobs["calls"] == 0


def test_gpu_options_and_execution_diagnostics(simulated_jobs):
    result = solve_qaoa(
        hamiltonian(),
        config=QaoaConfig(
            iterations=1,
            gpu_batched_shots=True,
            shot_branching_enable=False,
            shot_branching_sampling_enable=False,
        ),
    )
    options = simulated_jobs["backend_options"]
    assert options["device"] == "GPU" and options["batched_shots_gpu"]
    assert simulated_jobs["run_options"]["target_gpus"] == [0]
    assert options["batched_shots_gpu_max_qubits"] == 16
    assert options["cuStateVec_enable"] is False
    assert result.metadata["first_aer_execution"]["job_number"] == 1
    assert result.metadata["aer_execution"]["job_number"] == 4
    assert result.metadata["capabilities"]["devices"] == ["CPU", "GPU"]


def test_resource_limits():
    with pytest.raises(ValueError, match="qubits"):
        solve_qaoa(hamiltonian(2), config=QaoaConfig(max_active_qubits=1))


def test_expired_before_preparation():
    result = solve_qaoa(hamiltonian(), deadline=0)
    assert result.timed_out and not result.counts and result.sample_source is None


def test_real_noisy_work_and_seeds():
    config = QaoaConfig(
        simulator_device="CPU",
        threads=1,
        parallel_shots=1,
        optimization_level=1,
        shot_branching_sampling_enable=False,
        iterations=2,
        shots=8,
        final_shots=8,
        initial_point=(0.2, 0.3),
    )
    a = solve_qaoa(hamiltonian(), config=config, seed=7)
    b = solve_qaoa(hamiltonian(), config=config, seed=7)
    assert a.sample_source == "final" and not a.timed_out
    assert sum(a.counts.values()) == 8 and a.counts == b.counts
    assert a.metadata["objective_evaluations"] == 5
    assert a.metadata["iterations_completed"] == 2
    assert a.metadata["shots_completed"] == 48
    assert a.metadata["noise_ideal"] is False
    execution = a.metadata["aer_execution"]
    assert execution["method"] == "statevector" and execution["device"] == "CPU"
    assert execution["parallel_state_update"] == execution["parallel_shots"] == 1
    assert execution["max_memory_mb"] == 2048
    assert execution["shot_branching_enabled"] is True
    assert a.metadata["active_qubits"] <= 20
    assert a.metadata["simulation_qubits"] <= 20
    assert a.metadata["physical_qubits"] == b.metadata["physical_qubits"]
    assert len(set(x["seed"] for x in a.metadata["history"])) == 5
    assert a.mean_energy == pytest.approx(
        sum((5 + (1 if k == "0" else -1)) * v for k, v in a.counts.items()) / 8
    )
    assert (
        a.metadata["history"][0]["parameters"] != a.metadata["history"][1]["parameters"]
    )


def test_constant_shortcut():
    result = solve_qaoa(
        hamiltonian(constant=True),
        config=QaoaConfig(simulator_device="CPU", final_shots=8),
    )
    assert sum(result.counts.values()) == 8 and result.mean_energy == 5
    assert result.metadata["objective_evaluations"] == 0
    assert result.metadata["constant_shortcut"] is True


def test_active_noise_preserves_physical_channels_and_source():
    """Filtering unused sites must preserve channels, direction and readout."""
    from qiskit_aer.noise import NoiseModel, ReadoutError, pauli_error

    from quresal.qaoa import _active_noise_model

    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(pauli_error([("X", 0.1), ("I", 0.9)]), "x")
    noise.add_quantum_error(pauli_error([("X", 1)]), "sx", [5])
    noise.add_quantum_error(pauli_error([("Y", 1)]), "sx", [9])
    noise.add_quantum_error(pauli_error([("XY", 1)]), "cx", [5, 2])
    noise.add_quantum_error(pauli_error([("YX", 1)]), "cx", [2, 5])
    noise.add_quantum_error(pauli_error([("XX", 1)]), "cx", [5, 9])
    noise.add_all_qubit_readout_error(ReadoutError([[0.8, 0.2], [0.1, 0.9]]))
    noise.add_readout_error(ReadoutError([[0, 1], [1, 0]]), [5])
    noise.add_readout_error(ReadoutError([[0.7, 0.3], [0.4, 0.6]]), [9])
    original = noise.to_dict(serializable=True)
    trimmed = _active_noise_model(noise, [5, 2])
    expected = [
        e
        for e in original["errors"]
        if "gate_qubits" not in e or set(e["gate_qubits"][0]) <= {2, 5}
    ]
    assert trimmed.to_dict(serializable=True) == {"errors": expected}
    assert noise.to_dict(serializable=True) == original
    assert trimmed.noise_qubits == [2, 5]
    assert trimmed.basis_gates == noise.basis_gates


def test_fake_kingston_active_noise_is_exact():
    from quresal.qaoa import _active_noise_model, _snapshot

    device, simulator_class, _ = _snapshot()
    noise = simulator_class.from_backend(device).options.noise_model
    edge = list(device.coupling_map.get_edges())[-1]
    active = set(edge)
    expected = [
        e
        for e in noise.to_dict(serializable=True)["errors"]
        if "gate_qubits" not in e or set(e["gate_qubits"][0]) <= active
    ]
    trimmed = _active_noise_model(noise, edge)
    assert trimmed.to_dict(serializable=True) == {"errors": expected}
    assert {e["type"] for e in expected} == {"qerror", "roerror"}
    assert trimmed._custom_noise_passes == noise._custom_noise_passes


@pytest.fixture
def simulated_jobs(monkeypatch):
    from types import SimpleNamespace

    import quresal.qaoa as q

    clock = [0.0]
    settings = dict(
        expire_at=None, calls=0, labels=["0"], compiles=0, devices=("CPU", "GPU")
    )
    monkeypatch.setattr(q, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    real_transpile = q.transpile

    def compile_local(circuit, **kwargs):
        # A one-qubit simulator target is sufficient for controlled clocks.
        settings["compile_options"] = kwargs
        settings["compiles"] += 1
        result = real_transpile(
            circuit,
            basis_gates=["rz", "sx", "x", "cx"],
            optimization_level=1,
            seed_transpiler=7,
        )
        result._layout = SimpleNamespace(final_index_layout=lambda: [0])
        return result

    class Simulator:
        options = SimpleNamespace(noise_model=SimpleNamespace(is_ideal=lambda: False))

        def available_devices(self):
            return settings["devices"]

        def available_methods(self):
            return ("statevector",)

        @classmethod
        def from_backend(cls, backend, **kwargs):
            settings["backend_options"] = kwargs
            return cls()

        def set_options(self, **kwargs):
            settings["updated_options"] = kwargs

        def run(self, circuit, *, shots, seed_simulator, **run_options):
            settings["run_options"] = run_options
            if settings.get("backend_timeout"):
                raise TimeoutError("independent backend timeout")
            settings["calls"] += 1
            i = settings["calls"]
            label = settings["labels"][min(i - 1, len(settings["labels"]) - 1)]
            if settings["expire_at"] == i:
                clock[0] = 20.0
            result = SimpleNamespace(
                success=True,
                results=[SimpleNamespace(metadata={"num_qubits": 1, "job_number": i})],
                get_counts=lambda: {label: shots},
            )
            return SimpleNamespace(result=lambda: result)

    monkeypatch.setattr(q, "_snapshot", lambda: (None, Simulator, {"fixture": "clock"}))
    monkeypatch.setattr(
        q, "_active_noise_model", lambda noise, active: noise, raising=False
    )
    monkeypatch.setattr(q, "transpile", compile_local)
    return settings


def test_execution_optimizations_preserve_resource_limits(simulated_jobs):
    solve_qaoa(
        hamiltonian(),
        config=QaoaConfig(
            simulator_device="CPU",
            iterations=1,
            threads=1,
            parallel_shots=1,
            optimization_level=1,
            shot_branching_enable=True,
            shot_branching_sampling_enable=False,
            fusion_max_qubit=3,
        ),
    )
    options = simulated_jobs["backend_options"]
    assert options["method"] == "statevector" and options["device"] == "CPU"
    assert options["max_parallel_threads"] == options["max_parallel_shots"] == 1
    assert options["max_parallel_experiments"] == 1
    assert options["max_memory_mb"] == 2048 and options["enable_truncation"]
    assert options["shot_branching_enable"] is True
    assert options["fusion_max_qubit"] == 3


def test_timeout_retains_best_completed_batch(simulated_jobs):
    simulated_jobs.update(expire_at=2, labels=["0", "1"])
    r = solve_qaoa(
        hamiltonian(),
        config=QaoaConfig(iterations=1, shots=8, final_shots=8),
        deadline=10,
    )
    assert r.timed_out and r.sample_source == "optimization_partial"
    assert r.counts == {"1": 8} and r.mean_energy == 4
    assert r.metadata["objective_evaluations"] == 2
    assert r.metadata["shots_completed"] == 16


def test_timeout_batch_ties_keep_earliest(simulated_jobs):
    simulated_jobs.update(expire_at=2)
    r = solve_qaoa(hamiltonian(), config=QaoaConfig(iterations=1, shots=8), deadline=10)
    assert r.sampled_parameters == tuple(r.metadata["history"][0]["parameters"])


def test_final_overrun_retains_final(simulated_jobs):
    simulated_jobs.update(expire_at=4)
    r = solve_qaoa(
        hamiltonian(),
        config=QaoaConfig(iterations=1, shots=8, final_shots=16),
        deadline=10,
    )
    assert r.timed_out and r.sample_source == "final" and r.counts == {"0": 16}
    assert r.metadata["objective_evaluations"] == 3


def test_spsa_schedule_and_actual_work(simulated_jobs):
    cfg = QaoaConfig(iterations=2, shots=8, final_shots=8, initial_point=(0.2, 0.3))
    r = solve_qaoa(hamiltonian(), config=cfg)
    history = r.metadata["history"]
    assert len(history) == 5 and simulated_jobs["calls"] == 6
    plus, minus = [np.array(h["parameters"]) for h in history[:2]]
    assert (plus + minus) / 2 == pytest.approx([0.2, 0.3])
    assert np.abs((plus - minus) / 2) == pytest.approx([0.1, 0.1])
    assert np.abs(
        (np.array(history[2]["parameters"]) - history[3]["parameters"]) / 2
    ) == pytest.approx([0.1 / 2**0.101] * 2)


def test_malformed_counts_fail(simulated_jobs):
    simulated_jobs["labels"] = ["invalid"]
    with pytest.raises(ValueError, match="counts"):
        solve_qaoa(hamiltonian(), config=QaoaConfig(iterations=1, shots=8))


def test_routed_cap_before_submission(simulated_jobs, monkeypatch):
    import quresal.qaoa as q

    real_compile = q.transpile

    def expand(circuit, **kwargs):
        compiled = real_compile(circuit, **kwargs)
        from qiskit import QuantumRegister

        extra = QuantumRegister(1)
        compiled.add_register(extra)
        compiled.x(extra[0])
        return compiled

    monkeypatch.setattr(q, "transpile", expand)
    with pytest.raises(ValueError, match="routed active qubits"):
        solve_qaoa(hamiltonian(), config=QaoaConfig(max_active_qubits=1))
    assert simulated_jobs["calls"] == 0


def test_backend_timeout_propagates(simulated_jobs):
    simulated_jobs["backend_timeout"] = True
    with pytest.raises(TimeoutError, match="independent"):
        solve_qaoa(hamiltonian(), config=QaoaConfig(iterations=1))


def test_real_physical_permutation_and_native_edges(monkeypatch):
    from qiskit_ibm_runtime.fake_provider import FakeKingston

    import quresal.qaoa as q

    target = FakeKingston()
    edge = list(target.coupling_map.get_edges())[-1]
    real_compile = q.transpile

    def routed(circuit, **kwargs):
        compiled = real_compile(circuit, initial_layout=list(edge[::-1]), **kwargs)
        for instruction in compiled.data:
            if instruction.operation.name == "barrier":
                continue
            physical = tuple(compiled.find_bit(bit).index for bit in instruction.qubits)
            assert target.target.instruction_supported(
                instruction.operation.name, physical
            )
        return compiled

    monkeypatch.setattr(q, "transpile", routed)
    h = IsingHamiltonian(
        SparsePauliOp(["ZI", "IZ", "ZZ"], coeffs=[1, 0.5, 0.25]), 5.0, 1.0, ("a", "b")
    )
    r = solve_qaoa(
        h,
        config=QaoaConfig(simulator_device="CPU", iterations=1, shots=8, final_shots=8),
    )
    assert sorted(r.metadata["measurements"]) == sorted([[edge[1], 0], [edge[0], 1]])
    expected = 0.0
    for label, count in r.counts.items():
        z1, z0 = (1 - 2 * int(x) for x in label)
        expected += count * (5 + z1 + 0.5 * z0 + 0.25 * z0 * z1)
    assert r.mean_energy == pytest.approx(expected / 8)
