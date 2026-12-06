import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "solve_allocation.py"
SAMPLE = ROOT / "data" / "selective_mckp_4x2.json"


def run_command(path):
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--qaoa-simulator-device",
            "CPU",
            str(path),
            "--qaoa-iterations",
            "1",
            "--qaoa-shots",
            "8",
            "--qaoa-final-shots",
            "8",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_selective_sample_command(runner, monkeypatch, capsys, qaoa_result):
    data = runner.load_selective_mckp_data(SAMPLE)
    result = qaoa_result(data, [0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0])
    monkeypatch.setattr(runner, "solve_baseline", lambda *a, **k: result)
    assert runner.main([str(SAMPLE)]) == 0
    output = capsys.readouterr().out
    for field in (
        "Method: QAOA",
        "Groups: 4",
        "Budget: 10",
        "Allocation variables: 12",
        "QUBO variables: 16",
        "Penalty: 60",
        "Feasible allocation: True",
        "Raw selected profit: 34",
    ):
        assert field in output
    assert "GB" not in output and "Classical optimum" not in output


@pytest.fixture
def runner():
    spec = importlib.util.spec_from_file_location("allocation_runner", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tiny_path(tmp_path):
    path = tmp_path / "tiny.json"
    path.write_text(
        json.dumps(
            {
                "N": 2,
                "M": 2,
                "B": 4,
                "items": [[[8, 4], [3, 1]], [[7, 3], [2, 2]]],
                "correlation": "uncorrelated",
                "f": 0.5,
                "seed": 7,
                "generator_version": "0.1.0",
            }
        )
    )
    return path


@pytest.mark.parametrize(
    ("bits", "feasible", "cost", "profit", "group_lines"),
    [
        (
            [0, 0, 1, 0, 1, 0],
            True,
            4,
            10,
            [
                "Group 0: selected [2]; cost=1; profit=3",
                "Group 1: selected [1]; cost=3; profit=7",
            ],
        ),
        (
            [1, 0, 0, 1, 0, 0],
            True,
            0,
            0,
            [
                "Group 0: selected [0]; cost=0; profit=0; skipped",
                "Group 1: selected [0]; cost=0; profit=0; skipped",
            ],
        ),
        (
            [0, 0, 0, 1, 0, 0],
            False,
            0,
            0,
            [
                "Group 0: selected []; cost=0; profit=0; "
                "INVALID: expected exactly one choice",
            ],
        ),
        (
            [1, 1, 0, 1, 0, 0],
            False,
            4,
            8,
            [
                "Group 0: selected [0, 1]; cost=4; profit=8; "
                "INVALID: expected exactly one choice",
            ],
        ),
        (
            [0, 1, 1, 1, 0, 0],
            False,
            5,
            11,
            [
                "Group 0: selected [1, 2]; cost=5; profit=11; "
                "INVALID: expected exactly one choice",
            ],
        ),
        (
            [0, 1, 0, 0, 1, 0],
            False,
            7,
            15,
            [
                "Group 0: selected [1]; cost=4; profit=8",
                "Group 1: selected [1]; cost=3; profit=7",
            ],
        ),
    ],
)
def test_selective_reports_actual_selections(
    runner,
    tiny_path,
    monkeypatch,
    capsys,
    qaoa_result,
    bits,
    feasible,
    cost,
    profit,
    group_lines,
):
    calls = []
    data = runner.load_selective_mckp_data(tiny_path)
    candidate = qaoa_result(data, bits)

    def controlled_solve(data, method, *, config):
        calls.append(
            (
                method,
                config.qaoa.shots,
                config.qaoa.iterations,
                config.solver_seed,
                config.qaoa.time_limit_s,
            )
        )
        return candidate

    monkeypatch.setattr(runner, "solve_baseline", controlled_solve)
    assert runner.main([str(tiny_path)]) == 0
    output = capsys.readouterr().out
    assert calls == [("qaoa", 128, 25, 7, 300)]
    assert "Penalty: 21" in output
    assert f"Feasible allocation: {feasible}" in output
    assert f"Raw selected cost: {cost}/4" in output
    assert f"Raw selected profit: {profit}" in output
    for line in group_lines:
        assert line in output
    for i, group in enumerate((((0, 0), (8, 4), (3, 1)), ((0, 0), (7, 3), (2, 2)))):
        for j, (option_profit, option_cost) in enumerate(group):
            if bits[i * 3 + j]:
                assert (
                    f"Group {i} option {j}: profit={option_profit}; cost={option_cost}"
                    in output
                )
    if not feasible:
        assert "INFEASIBLE: raw totals do not describe a valid allocation" in output
    else:
        assert "INFEASIBLE" not in output


@pytest.mark.parametrize(
    "raw", [{"N": 2}, {"items": []}, {"B": True}, {"M": 2, "workloads": []}, []]
)
def test_selective_rejects_invalid_input(tmp_path, raw):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(raw))
    result = run_command(path)
    assert result.returncode != 0
    assert "error:" in result.stderr
    assert "Group 0:" not in result.stdout
    assert "Raw selected profit:" not in result.stdout


def test_ram_schema_is_rejected(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(
        json.dumps(
            {
                "name": "old",
                "capacity_gb": 2,
                "workloads": [
                    {
                        "name": "worker",
                        "minimum_ram_gb": 1,
                        "incremental_utilities": [5],
                    }
                ],
            }
        )
    )
    result = run_command(path)
    assert result.returncode == 2
    assert "missing required field: N" in result.stderr
    assert "Allocation" not in result.stdout


def test_selective_extra_metadata(tiny_path):
    raw = json.loads(tiny_path.read_text())
    raw.update(workloads=[], capacity_gb=3)
    tiny_path.write_text(json.dumps(raw))
    result = run_command(tiny_path)
    assert result.returncode == 0, result.stderr
    assert "Method: QAOA" in result.stdout


def test_standalone_controls(runner, tiny_path, monkeypatch, capsys, qaoa_result):
    candidate = qaoa_result(
        runner.load_selective_mckp_data(tiny_path), [0, 0, 1, 0, 1, 0]
    )
    calls = []

    def solve(data, method, *, config):
        calls.append(
            (
                method,
                config.qaoa.shots,
                config.qaoa.iterations,
                config.solver_seed,
                config.qaoa.time_limit_s,
            )
        )
        return candidate

    monkeypatch.setattr(runner, "solve_baseline", solve)
    assert (
        runner.main(
            [
                str(tiny_path),
                "--qaoa-shots",
                "3",
                "--qaoa-iterations",
                "1",
                "--solver-seed",
                "9",
                "--time-limit",
                "2",
            ]
        )
        == 0
    )
    assert calls == [("qaoa", 3, 1, 9, 2)]
    capsys.readouterr()


@pytest.mark.parametrize(
    "status,has_candidate,code",
    [("timeout", True, 0), ("timeout", False, 0), ("error", False, 1)],
)
def test_standalone_termination(
    runner, tiny_path, monkeypatch, capsys, qaoa_result, status, has_candidate, code
):
    import copy
    from dataclasses import replace

    result = qaoa_result(runner.load_selective_mckp_data(tiny_path), [0, 0, 1, 0, 1, 0])
    meta = copy.deepcopy(result.metadata)
    meta["deadline_exceeded"] = status == "timeout"
    meta["error"] = "controlled failure" if status == "error" else None
    if not has_candidate:
        for key in (
            "raw_bits",
            "allocation_bits",
            "selected_options_by_group",
            "energy",
            "raw_profit",
            "raw_total_cost",
            "invalid_groups",
            "budget_excess",
        ):
            meta["qaoa"][key] = None
    result = replace(
        result,
        status=status,
        choices=result.choices if has_candidate else None,
        profit=result.profit if has_candidate else None,
        total_cost=result.total_cost if has_candidate else None,
        solution_source="solver" if has_candidate else None,
        feasible=has_candidate,
        metadata=meta,
    )
    monkeypatch.setattr(runner, "solve_baseline", lambda *args, **kwargs: result)
    assert runner.main([str(tiny_path)]) == code
    output = capsys.readouterr()
    assert f"Status: {status}" in output.out
    if not has_candidate:
        assert "No QAOA candidate available" in output.out
        assert "Group 0:" not in output.out
        assert "Raw selected profit:" not in output.out
    else:
        assert "Raw selected profit: 10" in output.out
    if status == "error":
        assert "controlled failure" in output.err


@pytest.mark.parametrize(
    "args",
    [
        ("--qaoa-shots", "0"),
        ("--qaoa-iterations", "-1"),
        ("--time-limit", "nan"),
        ("--solver-seed", "-1"),
    ],
)
def test_standalone_argument_errors(tiny_path, args):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(tiny_path), *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 2 and not result.stdout
    assert "error:" in result.stderr


def test_standalone_missing_file(tmp_path):
    result = run_command(tmp_path / "missing.json")
    assert result.returncode == 1
    assert "input/output error:" in result.stderr
    assert "Traceback" not in result.stderr


def test_standalone_matches_comparison(tiny_path):
    # Aer branching can vary between processes despite equal circuits/seeds.
    # Compare the CLIs with the explicit repeatable unbranched CPU profile.
    standalone = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--qaoa-simulator-device",
            "CPU",
            str(tiny_path),
            "--no-qaoa-shot-branching",
            "--no-qaoa-shot-branching-sampling",
            "--qaoa-shots",
            "3",
            "--qaoa-iterations",
            "1",
            "--qaoa-final-shots",
            "8",
            "--solver-seed",
            "9",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=30,
    )
    comparison = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_baselines.py"),
            "--qaoa-simulator-device",
            "CPU",
            str(tiny_path),
            "--no-qaoa-shot-branching",
            "--no-qaoa-shot-branching-sampling",
            "--method",
            "qaoa",
            "--qaoa-shots",
            "3",
            "--qaoa-iterations",
            "1",
            "--qaoa-final-shots",
            "8",
            "--solver-seed",
            "9",
            "--json",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert standalone.returncode == comparison.returncode == 0
    item = json.loads(comparison.stdout)["results"][0]
    raw = item["metadata"]["qaoa"]
    assert f"Feasible allocation: {item['feasible']}" in standalone.stdout
    assert f"Raw selected profit: {raw['raw_profit']}" in standalone.stdout
    assert f"Raw selected cost: {raw['raw_total_cost']}/4" in standalone.stdout
    for i, selected in enumerate(raw["selected_options_by_group"]):
        assert f"Group {i}: selected {selected};" in standalone.stdout


def test_simulation_controls(runner, monkeypatch, capsys, qaoa_result):
    candidate = qaoa_result(runner.load_selective_mckp_data(SAMPLE), [1, 0, 0] * 4)
    seen = []

    def solve(data, method, *, config):
        seen.append(config.qaoa)
        return candidate

    monkeypatch.setattr(runner, "solve_baseline", solve)
    args = (
        [str(SAMPLE)]
        + []
        + [
            "--qaoa-simulator-device",
            "CPU",
            "--qaoa-optimization-level",
            "2",
            "--qaoa-threads",
            "4",
            "--qaoa-parallel-shots",
            "2",
            "--no-qaoa-shot-branching",
            "--no-qaoa-shot-branching-sampling",
            "--qaoa-fusion-max-qubit",
            "4",
        ]
    )
    assert runner.main(args) == 0
    c = seen[0]
    assert (c.simulator_device, c.optimization_level, c.threads, c.parallel_shots) == (
        "CPU",
        2,
        4,
        2,
    )
    assert c.shot_branching_enable is False and c.fusion_max_qubit == 4
    capsys.readouterr()
    assert runner.main([str(SAMPLE)] + []) == 0
    assert seen[-1].simulator_device == "GPU"
