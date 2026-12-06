import copy
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts/benchmark_qaoa.py"


@pytest.fixture
def benchmark():
    spec = importlib.util.spec_from_file_location("benchmark_qaoa", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def full_trial(seed, seconds, device="GPU"):
    return dict(
        status="completed",
        kind="solve",
        seed=seed,
        config=dict(
            depth=1,
            iterations=25,
            shots=128,
            final_shots=1024,
            max_memory_mb=2048,
            max_active_qubits=20,
            simulator_device=device,
        ),
        result=dict(
            status="feasible",
            wall_time_s=seconds,
            metadata=dict(
                qaoa=dict(
                    sample_source="final",
                    actual_shots=1024,
                    execution=dict(
                        objective_evaluations=51,
                        shots_completed=7552,
                        active_qubits=16,
                        simulation_qubits=16,
                        noise_ideal=False,
                        execution_options=dict(precision="double"),
                        first_aer_execution=dict(device=device, method="statevector"),
                        aer_execution=dict(device=device, method="statevector"),
                    ),
                )
            ),
        ),
    )


def test_paired_schedule_and_selection(benchmark):
    assert benchmark.confirmation_schedule() == [
        (7, "CPU"),
        (7, "GPU"),
        (11, "GPU"),
        (11, "CPU"),
        (19, "CPU"),
        (19, "GPU"),
    ]
    trials = [full_trial(s, t) for s, t in zip((7, 11, 19), (59, 58, 59), strict=True)]
    trials += [
        full_trial(s, t, "CPU")
        for s, t in zip((7, 11, 19), (200, 210, 190), strict=True)
    ]
    result = benchmark.summarize(trials)
    assert result["accepted"] and result["gpu_median_s"] == 59
    assert result["cpu_median_s"] == 200
    assert len(result["pairs"]) == 3
    for mutation in ("slow", "cpu", "timeout", "work", "final", "missing"):
        invalid = copy.deepcopy(trials)
        if mutation == "slow":
            invalid[0]["result"]["wall_time_s"] = 60
        if mutation == "cpu":
            invalid[0]["result"]["metadata"]["qaoa"]["execution"]["aer_execution"][
                "device"
            ] = "CPU"
        if mutation == "timeout":
            invalid[0]["result"]["status"] = "timeout"
        if mutation == "work":
            invalid[0]["result"]["metadata"]["qaoa"]["execution"][
                "objective_evaluations"
            ] = 50
        if mutation == "final":
            invalid[0]["result"]["metadata"]["qaoa"]["actual_shots"] = 8
        if mutation == "missing":
            invalid.pop()
        assert not benchmark.summarize(invalid)["accepted"]


def test_budget_and_trial_termination(benchmark, monkeypatch, tmp_path):
    clock = [0.0]
    killed = []

    class Process:
        pid = 12345
        returncode = -9

        def communicate(self, input=None, timeout=None):
            if input is not None:
                clock[0] += timeout
                raise benchmark.subprocess.TimeoutExpired("worker", timeout)
            return "", "interrupted"

    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(benchmark.subprocess, "Popen", lambda *a, **k: Process())
    monkeypatch.setattr(benchmark.os, "killpg", lambda *a: killed.append(a))
    runner = benchmark.TrialRunner(tmp_path / "input.json", budget_s=20)
    trial = runner.run("solve", {}, 7)
    assert trial["status"] == "terminated" and killed
    assert clock[0] <= 20
    clock[0] = 20
    assert runner.run("solve", {}, 7)["status"] == "not_started"


def test_report_and_output_protection(benchmark, tmp_path):
    path = tmp_path / "report.json"
    benchmark.write_report(path, {"trials": [], "accepted": False})
    assert json.loads(path.read_text())["accepted"] is False
    with pytest.raises(FileExistsError):
        benchmark.write_report(path, {})
    with pytest.raises(ValueError):
        benchmark.write_report(tmp_path / "invalid.json", {"bad": float("nan")})
    assert not (tmp_path / "invalid.json").exists()


def test_screen_selects_measured_gpu_profile(benchmark, monkeypatch):
    from quresal.qaoa import QaoaConfig

    monkeypatch.setattr(benchmark.os, "sched_getaffinity", lambda pid: set(range(12)))

    class Runner:
        started = 0

        def run(self, kind, config, seed, *, shots, stop):
            speed = 4 - config["optimization_level"]
            speed *= 0.2 if config["gpu_batched_shots"] else 1
            speed *= {1: 1, 2: 0.7, 4: 0.9}[config["threads"]]
            speed *= {2: 1.1, 3: 1, 4: 0.8, 5: 1.2}[config["fusion_max_qubit"]]
            return dict(
                kind=kind,
                config=config,
                seed=seed,
                status="completed",
                elapsed_start_s=0,
                result=dict(
                    execution=dict(
                        wall_time_s=speed,
                        aer_execution=dict(device="GPU"),
                        timings=dict(probe_execution_s=speed * shots / 128),
                    )
                ),
            )

    winner = benchmark.screen(Runner(), QaoaConfig)
    assert winner["simulator_device"] == "GPU"
    assert winner["gpu_batched_shots"] and not winner["shot_branching_enable"]
    assert (
        winner["optimization_level"],
        winner["threads"],
        winner["fusion_max_qubit"],
    ) == (3, 2, 4)


def test_termination_handles_child_exit_race(benchmark, monkeypatch, tmp_path):
    class Process:
        pid = 12345

        def communicate(self, input=None, timeout=None):
            if input is not None:
                raise benchmark.subprocess.TimeoutExpired("worker", timeout)
            return "", "already exited"

    monkeypatch.setattr(benchmark.subprocess, "Popen", lambda *a, **k: Process())

    def gone(*args):
        raise ProcessLookupError("child already exited")

    monkeypatch.setattr(benchmark.os, "killpg", gone)
    runner = benchmark.TrialRunner(tmp_path / "input.json", budget_s=20)
    assert runner.run("probe", {}, 7)["status"] == "terminated"
    assert len(runner.trials) == 1


def test_failed_worker_launch_is_retained(benchmark, monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise OSError("cannot start worker")

    monkeypatch.setattr(benchmark.subprocess, "Popen", fail)
    runner = benchmark.TrialRunner(tmp_path / "input.json", budget_s=20)
    result = runner.run("probe", {}, 7)
    assert result["status"] == "error" and "cannot start worker" in result["stderr"]
    assert runner.trials == [result]
