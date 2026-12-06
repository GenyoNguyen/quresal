import os
import subprocess

import pytest
from qiskit.quantum_info import SparsePauliOp

from quresal.ising import IsingHamiltonian
from quresal.qaoa import QaoaConfig, solve_qaoa


@pytest.fixture
def gpu_ready():
    try:
        status = subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=10)
        ready = status.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        ready = False
    if not ready:
        if os.environ.get("QURESAL_REQUIRE_GPU") == "1":
            pytest.fail("Required GPU is not accessible from this execution context")
        pytest.skip("GPU hardware integration requires accessible NVIDIA device")


@pytest.mark.parametrize("batched", [False, True])
def test_real_noisy_gpu_work_and_accounting(gpu_ready, batched):
    h = IsingHamiltonian(
        SparsePauliOp(["IZ", "ZI", "ZZ"], coeffs=[1, 0.5, 0.25]),
        5.0,
        1.0,
        ("a", "b"),
    )
    result = solve_qaoa(
        h,
        config=QaoaConfig(
            iterations=1,
            shots=8,
            final_shots=8,
            simulator_device="GPU",
            gpu_batched_shots=batched,
            shot_branching_enable=not batched,
            shot_branching_sampling_enable=not batched,
        ),
    )
    assert result.sample_source == "final" and not result.timed_out
    assert result.metadata["objective_evaluations"] == 3
    assert result.metadata["shots_completed"] == 32
    assert sum(result.counts.values()) == 8
    assert result.metadata["noise_ideal"] is False
    assert result.metadata["execution_options"]["precision"] == "double"
    for key in ("first_aer_execution", "aer_execution"):
        assert result.metadata[key]["device"] == "GPU"
        assert result.metadata[key]["method"] == "statevector"
    expected = 0.0
    for label, count in result.counts.items():
        z1, z0 = (1 - 2 * int(x) for x in label)
        expected += count * (5 + z0 + 0.5 * z1 + 0.25 * z0 * z1)
    assert result.mean_energy == pytest.approx(expected / 8, abs=1e-10)
